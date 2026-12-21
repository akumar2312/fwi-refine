"""Figures of the paper from the executed results in Drive. Examples: the test models at the 10th, 50th and 90th percentiles of the MAE change, and the worst one (fixed rule)."""
import os, json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.environ.get("FWI_REFINE_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # repository root (results/), or the Drive folder with data/openfwi for the model figures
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
    for fam, mk, col in (("cfb", "o", "#257de0"), ("fvb", "^", "#f47230")):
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


# ---------------------------------------------------------------- additional figures (validated categorical slots 1-3)
C_REF, C_INV, C_TRUE, C_GREY = "#257de0", "#f47230", "#00b894", "#666666"
NAME = {"cfb": "CurveFault-B", "fvb": "FlatVel-B"}


def J(fam, tag, g):
    p = f"{R}/results/hyb_{fam}/{tag}__{fam}{g}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def design(fam): return json.load(open(f"{R}/results/{fam}_design.json"))


def fig_chi2():
    """Distribution of the reduced misfit: InversionNet prediction, refined model, true model (log scale)."""
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True, sharey=False)
    bins = np.logspace(-0.5, 3.3, 39)
    for a, fam in zip(ax, ("cfb", "fvb")):
        T = design(fam)["test"]
        I = [J(fam, "invnet", g) for g in T]; P = [J(fam, "ms_px", g) for g in T]
        for vals, lab, col in (([x["chi2"] for x in I], "InversionNet", C_INV), ([x["chi2"] for x in P], "refined", C_REF),
                               ([x["chi2_true"] for x in P], "true model", C_TRUE)):
            a.hist(vals, bins=bins, histtype="step", lw=1.6, color=col, label=f"{lab} (median {np.median(vals):.3g})")
        a.axvline(1, color=C_GREY, lw=0.7, ls="--"); a.set_xscale("log")
        a.set_xlabel(r"reduced misfit $\chi^2_\nu$"); a.set_ylabel("number of models"); a.set_title(f"{NAME[fam]} ({len(T)} models)", fontsize=8)
        a.legend(frameon=False, fontsize=7, loc="upper right")
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(f"{OUT}/fig_chi2.pdf"); plt.close(fig)


def fig_ablation():
    """Per-model change in MAE relative to the InversionNet prediction for every variant (CurveFault-B subset)."""
    sub = design("cfb")["sub"]
    tags = [("ms_l2", "single-start\nFWI"), ("ms", "multistart"), ("ms_long", "multistart\n(33k)"), ("px_only", "pixel\nonly"),
            ("ss_ms_px", "single-start\n+ pixel"), ("ms_px", "multistart\n+ pixel"), ("mean_ms_px", "mean model\n+ both stages")]
    inv = np.array([J("cfb", "invnet", g)["mae_n"] for g in sub])
    D = [np.array([J("cfb", t, g)["mae_n"] for g in sub]) - inv for t, _ in tags]
    fig, a = plt.subplots(figsize=(7.4, 2.8), constrained_layout=True)
    a.axhline(0, color=C_GREY, lw=0.8)
    bp = a.boxplot(D, widths=0.5, showfliers=False, patch_artist=True, medianprops=dict(color="black", lw=1.2))
    for k, b in enumerate(bp["boxes"]):
        b.set_facecolor(C_REF if tags[k][0] == "ms_px" else "#dddddd"); b.set_edgecolor(C_GREY); b.set_alpha(0.9)
    rng = np.random.default_rng(0)
    for k, d in enumerate(D):
        a.scatter(k + 1 + rng.uniform(-0.12, 0.12, len(d)), d, s=9, color="black", alpha=0.55, zorder=3, linewidths=0)
    top = max(d.max() for d in D) + 0.02
    for k, d in enumerate(D):
        a.text(k + 1, top, f"{np.sum(d < 0)}/{len(d)} improved", ha="center", fontsize=7)
    a.set_xticks(range(1, len(tags) + 1), [t[1] for t in tags]); a.set_ylim(min(d.min() for d in D) - 0.02, top + 0.03)
    a.set_ylabel("MAE change vs InversionNet\n(negative = better)")
    a.spines[["top", "right"]].set_visible(False)
    fig.savefig(f"{OUT}/fig_ablation.pdf"); plt.close(fig)


def fig_noise():
    """MAE of InversionNet and of the refined model against the noise level (CurveFault-B subset, paired models)."""
    sub = design("cfb")["sub"]; lev = [1, 5, 10]
    tag = {1: ("invnet", "ms_px"), 5: ("noise5_invnet", "noise5_ms_px"), 10: ("noise10_invnet", "noise10_ms_px")}
    fig, a = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
    for j, (lab, col) in enumerate((("InversionNet", C_INV), ("refined", C_REF))):
        M = np.array([[J("cfb", tag[l][j], g)["mae_n"] for g in sub] for l in lev])
        for m in M.T: a.plot(lev, m, color=col, alpha=0.18, lw=0.8)
        a.plot(lev, M.mean(1), color=col, lw=2, marker="o", ms=5, label=f"{lab} (mean)")
    a.set_xticks(lev, ["1 %", "5 %", "10 %"]); a.set_xlabel("noise level (fraction of RMS)"); a.set_ylabel("MAE (normalised)")
    a.legend(frameon=False, fontsize=7); a.spines[["top", "right"]].set_visible(False)
    fig.savefig(f"{OUT}/fig_noise.pdf"); plt.close(fig)


def fig_fvb_diag():
    """FlatVel-B (a) and CurveVel-B (b): solver fidelity (chi2 of the true model) against the change in MAE; open = flagged (refined chi2 > 2)."""
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True, sharey=True)
    for a, fam, name in ((ax[0], "fvb", "(a) FlatVel-B"), (ax[1], "cvb", "(b) CurveVel-B (pre-registered)")):
        T = design(fam)["test"]
        I = [J(fam, "invnet", g) for g in T]; P = [J(fam, "ms_px", g) for g in T]
        ct = np.array([p["chi2_true"] for p in P]); d = np.array([p["mae_n"] - i["mae_n"] for p, i in zip(P, I)])
        fl = np.array([p["chi2"] > 2 for p in P])
        a.axhline(0, color=C_GREY, lw=0.8); a.axvline(2, color=C_GREY, lw=0.8, ls="--")
        a.scatter(ct[~fl], d[~fl], s=18, color=C_REF, label=r"refined $\chi^2_\nu\leq2$", zorder=3)
        a.scatter(ct[fl], d[fl], s=22, facecolors="none", edgecolors=C_INV, linewidths=1.2, label=r"flagged: refined $\chi^2_\nu>2$", zorder=3)
        a.set_xscale("log"); a.set_yscale("symlog", linthresh=0.02); a.set_yticks([-0.02, 0, 0.02, 0.1, 0.5]); a.set_yticklabels(["-0.02", "0", "0.02", "0.1", "0.5"])
        a.set_xlabel(r"$\chi^2_\nu$ of true model (solver fidelity)"); a.set_title(name, fontsize=8, loc="left")
        a.text(2.2, -0.03, "true model not explained\nby solver (right of line)", fontsize=6.5, color=C_GREY, va="top")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("MAE change vs InversionNet"); ax[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(f"{OUT}/fig_fvb_diag.pdf"); plt.close(fig)


def fig_fvb_examples():
    """FlatVel-B, fixed rule: consistent model with the median MAE change, and the inconsistent model with the largest MAE increase."""
    T = design("fvb")["test"]
    I = {g: J("fvb", "invnet", g) for g in T}; P = {g: J("fvb", "ms_px", g) for g in T}
    ok = sorted([g for g in T if P[g]["chi2_true"] <= 2], key=lambda g: P[g]["mae_n"] - I[g]["mae_n"])
    bad = sorted([g for g in T if P[g]["chi2_true"] > 2], key=lambda g: P[g]["mae_n"] - I[g]["mae_n"])
    rows = [("consistent", ok[(len(ok) - 1) // 2]), ("inconsistent", bad[-1])]
    fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.7), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 1, 0.9]))
    for r, (lab, g) in enumerate(rows):
        vt = truth("fvb", g); vi = res("fvb", "invnet", g)[1]; vp = res("fvb", "ms_px", g)[1]
        for c, (v, t) in enumerate(((vt, "true model"), (vi, f"InversionNet  MAE {I[g]['mae_n']:.3f}"), (vp, f"refined  MAE {P[g]['mae_n']:.3f}"))):
            h = ax[r, c].imshow(v, cmap="viridis", vmin=1500, vmax=4500, extent=(0, 0.7, 0.7, 0)); ax[r, c].set_title(t, fontsize=7)
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        ax[r, 0].set_ylabel(f"{lab}, model {g}\ntrue $\\chi^2_\\nu$ = {P[g]['chi2_true']:.1f}", fontsize=7)
        z = np.arange(70) * 0.01; x = 35
        for v, col, l in ((vt, C_TRUE, "true"), (vi, C_INV, "InversionNet"), (vp, C_REF, "refined")):
            ax[r, 3].plot(v[:, x], z, color=col, lw=1.4, label=l)
        ax[r, 3].invert_yaxis(); ax[r, 3].set_xlabel("velocity at x = 0.35 km (m/s)", fontsize=7); ax[r, 3].set_ylabel("depth (km)", fontsize=7)
        ax[r, 3].spines[["top", "right"]].set_visible(False)
    ax[0, 3].legend(frameon=False, fontsize=6)
    fig.colorbar(h, ax=ax[:, :3], shrink=0.6, label="velocity (m/s)", location="bottom")
    fig.savefig(f"{OUT}/fig_fvb_examples.pdf"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_examples(); fig_scatter(); fig_chi2(); fig_ablation(); fig_noise(); fig_fvb_diag(); fig_fvb_examples(); print("figures written to", OUT)
