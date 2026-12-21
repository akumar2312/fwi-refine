"""Deep-learning start + physics refinement on OpenFWI: shared code of notebooks 08 (CurveFault-B) and 09 (FlatVel-B).

A trained InversionNet predicts the velocity model from the recorded data; acoustic FWI (mfwi.py) then refines it against the same
recorded data. Every run is saved as JSON + NPZ as soon as it finishes; finished runs are skipped on restart.
The true model is used only to score results.
"""
import os, json, time, shutil, threading
import numpy as np
import mfwi as M

FAM = {"cfb": dict(ds="curvefault-b", split="curvefault_b", dmin=-24.93, dmax=50.98),
       "fvb": dict(ds="flatvel-b", split="flatvel_b", dmin=-27.17, dmax=56.05),
       "cvb": dict(ds="curvevel-b", split="curvevel_b", dmin=-29.04, dmax=57.03)}   # data range from OpenFWI's dataset_config.json
PILOT = {"cfb": {0, 250, 2000, 2250, 4000, 4250}}             # the 6 models of notebook 07, used to design the method; excluded from tests
ALPHAS = (0.03, 0.1, 0.3)                                     # TV weights of the pixel stage (held-out receivers pick one)
B_MS, B_PX = 24000, 9000                                      # shot-solve budgets: multistart, pixel stage


def pairs_of(src, split):
    """(data file, label file) names in Drive, in the order of OpenFWI's split file"""
    out = []
    for l in open(f"{src}/{split}.txt").read().split("\n"):
        if l.strip(): out.append(tuple(q.split("FWIOpenData/")[1].replace("/", "__") for q in l.split()))
    return out


def copy_local(src, loc, names, workers=8):
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(loc, exist_ok=True)
    def cp(n):
        if not os.path.exists(f"{loc}/{n}") or os.path.getsize(f"{loc}/{n}") != os.path.getsize(f"{src}/{n}"): shutil.copyfile(f"{src}/{n}", f"{loc}/{n}")
    with ThreadPoolExecutor(workers) as ex: list(ex.map(cp, names))


def load_net(ckpt):
    import torch, network
    net = network.model_dict["InversionNet"](upsample_mode=None, sample_spatial=1.0, sample_temporal=1, norm="bn").cuda().eval()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    net.load_state_dict(network.replace_legacy(ck["model"]))
    return net, int(ck["epoch"])


def predict_batch(net, d, dmin, dmax):
    """InversionNet prediction (m/s) of gathers d (n, 5, 1000, 70) with OpenFWI's own transforms"""
    import torch, transforms as T
    lmin, lmax = T.log_transform(dmin), T.log_transform(dmax)
    x = ((T.log_transform(np.asarray(d, np.float32)) - lmin) / (lmax - lmin) * 2 - 1).astype(np.float32)
    with torch.no_grad():
        y = np.concatenate([net(torch.from_numpy(x[b:b + 100]).cuda()).cpu().numpy() for b in range(0, len(x), 100)])
    return (y[:, 0] * 1500.0 + 3000.0).astype(np.float32)


def predict_files(ckpt, data_files, dmin, dmax):
    import torch
    net, ep = load_net(ckpt)
    out = np.concatenate([predict_batch(net, np.load(f, mmap_mode="r"), dmin, dmax) for f in data_files])
    del net; torch.cuda.empty_cache()
    return out, ep


def sigma_model(eng, V, D, fmin=3.0):
    """RMS residual (processed reference band) of the TRUE models of training gathers: modelling error of our solver vs OpenFWI's"""
    import jax.numpy as jnp
    S = eng.S; H = jnp.asarray(M.butter(eng._f_raw, fmin, eng.fmax_ref)); r = []
    for v, d in zip(V, D):
        p = M.filt(S.fwd(jnp.asarray(v, jnp.float32), jnp.asarray(S.src_x)), H, S.nt)[:, ::eng.dec]
        q = M.filt(jnp.asarray(d, jnp.float32), H, S.nt)[:, ::eng.dec]
        r.append(float(jnp.sqrt(jnp.mean((p - q) ** 2))))
    return np.asarray(r)


def add_noise_like(d, seed):
    """unit-RMS-scaled white noise per gather (shot): noise * rms(gather) * N(0, 1)"""
    rng = np.random.default_rng(10_000 + seed)
    rms = np.sqrt(np.mean(d ** 2, axis=(-2, -1), keepdims=True))
    return (rms * rng.standard_normal(d.shape)).astype(np.float32)


_SS = None
def ofwi_metrics(v, vt):
    """OpenFWI definitions: velocity normalised to [-1, 1] by 1500-4500 m/s; SSIM (window 11) on (x/2 + 0.5); plus m/s"""
    global _SS
    import torch, pytorch_ssim
    if _SS is None: _SS = pytorch_ssim.SSIM(window_size=11)
    v, vt = np.asarray(v, np.float64), np.asarray(vt, np.float64)
    a, b = (v - 3000) / 1500, (vt - 3000) / 1500
    sh = (-1, 1) + a.shape[-2:]
    s = float(_SS(torch.from_numpy(b.reshape(sh) / 2 + 0.5).float(), torch.from_numpy(a.reshape(sh) / 2 + 0.5).float()))
    return dict(mae_n=float(np.mean(np.abs(a - b))), rmse_n=float(np.sqrt(np.mean((a - b) ** 2))), ssim_n=s,
                mae_ms=float(np.mean(np.abs(v - vt))), rmse_ms=float(np.sqrt(np.mean((v - vt) ** 2))))


class Bench:
    """One family: data, predictions, engines (one per thread) and the run functions."""

    def __init__(self, fam, calib, loc, pairs, VP, VT, out, sigma_model, v_mean=None):
        self.fam, self.calib, self.loc, self.pairs, self.VP, self.VT, self.out = fam, calib, loc, pairs, VP, VT, out
        self.SM, self.v_mean = sigma_model, v_mean
        self._tl = threading.local(); self.noisy_pred = {}
        os.makedirs(out, exist_ok=True)

    def engine(self):
        if not hasattr(self._tl, "eng"):
            c = self.calib
            kw = {k: c[k] for k in ("t0", "src_x", "amp", "order", "fs", "src_z", "rec_z", "npad") if k in c}
            self._tl.eng = M.Engine(M.Solver(**kw))
        return self._tl.eng

    def data(self, g):
        f, i = divmod(g, 500)
        return np.asarray(np.load(f"{self.loc}/{self.pairs[f][0]}", mmap_mode="r")[i], np.float32)

    def problem(self, g, v_init, noise=0.01, seed=0):
        return M.Problem(self.engine(), self.data(g), self.SM, noise_frac=noise, fmin=3.0, v_init=np.clip(v_init, 1450, 4650),
                         seed=seed, name=f"{self.fam}{g}")

    def save(self, tag, g, v, pb, vt, v_start, extra, arrays=None):
        rec = dict(family=self.fam, g=int(g), method=tag, chi2_true=pb.chi2_of_v(vt), **ofwi_metrics(v, vt),
                   **{"start_" + a: b for a, b in ofwi_metrics(v_start, vt).items()}, **extra)
        p = f"{self.out}/{tag}__{self.fam}{g}"
        np.savez_compressed(p + ".npz", v=np.asarray(v, np.float32), **(arrays or {}))
        json.dump(M.to_json(rec), open(p + ".json.part", "w")); os.rename(p + ".json.part", p + ".json")
        return rec

    def done(self, tag, g): return os.path.exists(f"{self.out}/{tag}__{self.fam}{g}.json")

    def ms_px(self, g, v0, prefix, noise=0.01, seed=0, method="multistart"):
        """stage 1 (multistart, or single start with method="ms_l2"; B_MS) from v0, then the pixel stage (B_PX); saves both stages"""
        vt = self.VT[g]
        if self.done(prefix + "ms_px", g): return
        pb = self.problem(g, v0, noise, seed)
        t = time.time(); o = M.run_method(pb, method, vt, seed=seed, cfg=dict(budget=B_MS)); t1 = time.time() - t
        self.save(prefix + "ms", g, o["v"], pb, vt, pb.v_init, dict(chi2=o["chi2"], chi2_start=pb.chi2_of_v(pb.v_init), solves=o["solves"], wall=t1))
        t = time.time(); s0 = pb.eng.solves
        v, info = M.pixel_stage(pb, o["v"], alphas=ALPHAS, budget=B_PX); t2 = time.time() - t
        return self.save(prefix + "ms_px", g, v, pb, vt, pb.v_init,
                         dict(chi2=float(info["chi2"][info["pick"]]), chi2_ms=info["chi2_start"], alpha=float(info["alphas"][info["pick"]]),
                              E_val_all=info["E_val"].tolist(), chi2_all=info["chi2"].tolist(),
                              mae_all=[ofwi_metrics(V, vt)["mae_n"] for V in info["V"]],
                              solves=o["solves"] + pb.eng.solves - s0, wall=t1 + t2), dict(v_ms=o["v"]))

    def run(self, kind, g):
        vt, vp = self.VT[g], self.VP[g]
        if kind == "main":                                    # InversionNet start: multistart + pixel stage
            if not self.done("invnet", g):
                pb = self.problem(g, vp)
                self.save("invnet", g, np.clip(vp, 1450, 4650), pb, vt, vp, dict(chi2=pb.chi2_of_v(np.clip(vp, 1450, 4650)), solves=0, wall=0.0))
            return self.ms_px(g, vp, "")
        if kind == "px_only":                                 # ablation: pixel stage directly on the prediction, same total budget
            if self.done("px_only", g): return
            pb = self.problem(g, vp); t = time.time(); s0 = pb.eng.solves
            v, info = M.pixel_stage(pb, pb.v_init, alphas=ALPHAS, budget=B_MS + B_PX)
            return self.save("px_only", g, v, pb, vt, pb.v_init, dict(chi2=float(info["chi2"][info["pick"]]), alpha=float(info["alphas"][info["pick"]]),
                             mae_all=[ofwi_metrics(V, vt)["mae_n"] for V in info["V"]], solves=pb.eng.solves - s0, wall=time.time() - t))
        if kind in ("ms_long", "ms_l2"):                      # ablations: multistart with the same total budget; single start
            if self.done(kind, g): return
            pb = self.problem(g, vp); t = time.time()
            o = M.run_method(pb, "multistart" if kind == "ms_long" else "ms_l2", vt, cfg=dict(budget=B_MS + B_PX if kind == "ms_long" else B_MS))
            return self.save(kind, g, o["v"], pb, vt, pb.v_init, dict(chi2=o["chi2"], solves=o["solves"], wall=time.time() - t))
        if kind == "ss_px":                                   # ablation: single-start stage 1, then the pixel stage (same 33k budget)
            return self.ms_px(g, vp, "ss_", method="ms_l2")
        if kind == "mean":                                    # no deep learning: start from the mean training model
            return self.ms_px(g, self.v_mean, "mean_")
        if kind.startswith("noise"):                          # noisier data, for the network and for the refinement
            lev = float(kind[5:]) / 100.0
            if not self.done(f"{kind}_invnet", g):
                pb = self.problem(g, self.noisy_pred[(lev, g)], noise=lev)
                vpn = np.clip(self.noisy_pred[(lev, g)], 1450, 4650)
                self.save(f"{kind}_invnet", g, vpn, pb, vt, vpn, dict(chi2=pb.chi2_of_v(vpn), solves=0, wall=0.0))
            return self.ms_px(g, self.noisy_pred[(lev, g)], f"{kind}_", noise=lev)
        raise ValueError(kind)


def run_jobs(bench, jobs, workers=6, log=print):
    from concurrent.futures import ThreadPoolExecutor
    def one(j):
        t = time.time()
        try:
            r = bench.run(*j)
            if r: log(f"{j}: MAE {r['start_mae_n']:.4f}->{r['mae_n']:.4f}  SSIM {r['start_ssim_n']:.4f}->{r['ssim_n']:.4f}  chi2 {r['chi2']:.2f} "
                      f"(true {r['chi2_true']:.2f})  {time.time() - t:.0f}s", flush=True)
        except Exception as err:
            import traceback; log("FAILED", j, repr(err), traceback.format_exc()[-1500:], flush=True)
    with ThreadPoolExecutor(workers) as ex: list(ex.map(one, jobs))


def table(out):
    import glob, pandas as pd
    df = pd.DataFrame([json.load(open(p)) for p in glob.glob(f"{out}/*.json")])
    return df
