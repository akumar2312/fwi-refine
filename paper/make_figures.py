"""Figures of the paper from the executed results in Drive. Examples: the test models at the 10th, 50th and 90th percentiles of the MAE change, and the worst one (fixed rule)."""
import os, json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.environ.get("FWI_REFINE_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # repository root (results/), or the Drive folder with data/openfwi for the example figure
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
plt.rcParams.update({"font.size": 8, "font.family": "serif"})


def pairs_of(split):
    out = []
    for l in open(f"{R}/data/openfwi/{split}.txt").read().split("\n"):
        if l.strip(): out.append(tuple(q.split("FWIOpenData/")[1].replace("/", "__") for q in l.split()))
    return out


def truth(fam, g):
    pr = pairs_of({"cfb": "curvefault_b_val", "fvb": "flatvel_b_val"}[fam])
    f, i = divmod(g, 500)
    return np.load(f"{R}/data/openfwi/{pr[f][1]}", mmap_mode="r")[i, 0].astype(np.float32)


def res(fam, m, g):
    p = f"{R}/results/hyb_{fam}/{m}__{fam}{g}"
    return (json.load(open(p + ".json")), np.load(p + ".npz")["v"]) if os.path.exists(p + ".json") else (None, None)


def fig_examples(fam="cfb", n=4):
    d = json.load(open(f"{R}/results/{fam}_design.json"))
    gs = [g for g in d["test"] if res(fam, "ms_px", g)[0] is not None]
    if not gs: return
    dm = sorted(gs, key=lambda g: res(fam, "ms_px", g)[0]["mae_n"] - res(fam, "invnet", g)[0]["mae_n"])
    qs = [("10th pct.", dm[int(0.1 * (len(dm) - 1))]), ("median", dm[int(0.5 * (len(dm) - 1))]), ("90th pct.", dm[int(0.9 * (len(dm) - 1))]), ("worst", dm[-1])]
    lab = {g: q for q, g in qs}; gs = [g for _, g in qs]
    fig, ax = plt.subplots(len(gs), 5, figsize=(7.2, 1.55 * len(gs)), constrained_layout=True)
    ax = np.atleast_2d(ax)
    for r, g in enumerate(gs):
        vt = truth(fam, g); ri, vi = res(fam, "invnet", g); rp, vp = res(fam, "ms_px", g)
        ims = [(vt, "true model", None), (vi, f"InversionNet  MAE {ri['mae_n']:.3f}", None), (vp, f"refined  MAE {rp['mae_n']:.3f}", None)]
        for c, (v, t, _) in enumerate(ims):
            h = ax[r, c].imshow(v, cmap="viridis", vmin=1500, vmax=4500, extent=(0, 0.7, 0.7, 0)); ax[r, c].set_title(t, fontsize=7)
        for c, v in ((3, vi), (4, vp)):
            e = ax[r, c].imshow(np.abs(v - vt), cmap="magma", vmin=0, vmax=1000, extent=(0, 0.7, 0.7, 0))
        ax[r, 3].set_title("|error| InversionNet", fontsize=7); ax[r, 4].set_title("|error| refined", fontsize=7)
        for a in ax[r]: a.set_xticks([]); a.set_yticks([])
        ax[r, 0].set_ylabel(f"{lab[g]} (model {g})\ndepth 0-0.7 km", fontsize=7)
    fig.colorbar(h, ax=ax[:, :3], shrink=0.6, label="velocity (m/s)", location="bottom")
    fig.colorbar(e, ax=ax[:, 3:], shrink=0.8, label="absolute error (m/s)", location="bottom")
    fig.savefig(f"{OUT}/fig_examples.pdf"); plt.close(fig)


def fig_scatter():
    """Per-model metrics; open markers: refined chi2 > 2 (flagged by the data-only check)."""
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3), constrained_layout=True)
    for fam, mk, col in (("cfb", "o", "#2a6fb0"), ("fvb", "^", "#d9622b")):
        rows = [json.load(open(p)) for p in glob.glob(f"{R}/results/hyb_{fam}/ms_px__*.json")]
        if not rows: continue
        name = {"cfb": "CurveFault-B", "fvb": "FlatVel-B"}[fam]
        for flag in (False, True):
            r_ = [r for r in rows if (r["chi2"] > 2) == flag]
            if not r_: continue
            kw = dict(s=14, marker=mk, alpha=0.85, linewidths=0.8)
            kw.update(dict(facecolors="none", edgecolors=col) if flag else dict(c=col))
            lab = f"{name}, flagged ($\\chi^2_\\nu>2$)" if flag else name
            ax[0].scatter([r["start_mae_n"] for r in r_], [r["mae_n"] for r in r_], label=lab, **kw)
            ax[1].scatter([r["start_ssim_n"] for r in r_], [r["ssim_n"] for r in r_], **kw)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    for a, lab, lim in ((ax[0], "MAE", (0.002, 0.7)), (ax[1], "SSIM", (0.3, 1.0))):
        a.plot(lim, lim, "k--", lw=0.7); a.set_xlim(lim); a.set_ylim(lim); a.set_aspect("equal")
        a.set_xlabel(f"{lab}, InversionNet prediction"); a.set_ylabel(f"{lab}, refined model")
    ax[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(f"{OUT}/fig_scatter.pdf"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_examples(); fig_scatter(); print("figures written to", OUT)
