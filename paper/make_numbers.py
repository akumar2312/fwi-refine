"""Writes numbers.tex, tab_main.tex and tab_ablation.tex from the executed results in Drive (no number is typed by hand).
Run: python make_numbers.py  (reads the Google Drive for desktop mirror)."""
import os, re, json, glob
import numpy as np

R = os.path.join(os.environ.get("FWI_REFINE_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "results")
OUT = os.path.dirname(os.path.abspath(__file__))


def load(fam):
    rows = [json.load(open(p)) for p in glob.glob(f"{R}/hyb_{fam}/*.json")]
    by = {}
    for r in rows: by.setdefault(r["method"], {})[r["g"]] = r
    return by


def test_log(path):
    if not os.path.exists(path): return None
    s = open(path).read()
    g = lambda k: float(re.findall(rf"^{k}: ([0-9.]+)", s, re.M)[-1])
    try: return dict(mae=g("MAE"), rmse=float(np.sqrt(g("MSE"))), ssim=g("SSIM"))
    except IndexError: return None


def sci(p):
    if p is None: return "--"
    m, e = f"{p:.1e}".split("e"); return f"{m}\\times10^{{{int(e)}}}"


def f4(x): return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"
def f3(x): return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
def f2(x): return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"
def f0(x): return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0f}"


def stats(by, m, gs, k):
    v = [by[m][g][k] for g in gs if g in by.get(m, {})]
    return (float(np.mean(v)) if v else None), len(v)


def med(by, m, gs, k):
    v = [by[m][g][k] for g in gs if g in by.get(m, {})]
    return float(np.median(v)) if v else None


def paired(by, m, gs, k="mae_n", ref="invnet"):
    from scipy.stats import wilcoxon
    x = [(by[ref][g][k], by[m][g][k]) for g in gs if g in by.get(m, {}) and g in by.get(ref, {})]
    if len(x) < 6: return None, None, len(x)
    a, b = np.array(x).T
    better = float(np.mean(b < a) * 100) if k != "ssim_n" else float(np.mean(b > a) * 100)
    return better, float(wilcoxon(a, b).pvalue), len(x)


N = {}
cfb, fvb = load("cfb"), load("fvb")
dc = json.load(open(f"{R}/cfb_design.json")) if os.path.exists(f"{R}/cfb_design.json") else {}
dv = json.load(open(f"{R}/fvb_design.json")) if os.path.exists(f"{R}/fvb_design.json") else {}
TEST_C, SUB_C = dc.get("test", []), dc.get("sub", [])
TEST_F, SUB_F = dv.get("test", []), dv.get("sub", [])
done_c = [g for g in TEST_C if g in cfb.get("ms_px", {})]
done_f = [g for g in TEST_F if g in fvb.get("ms_px", {})]
N["NtestCfb"] = str(len(done_c)); N["NtestFvb"] = str(len(done_f)); N["NsubCfb"] = str(len([g for g in SUB_C if g in cfb.get("ms_px", {})]))
N["SigmaModCfb"] = f"{dc['sigma_model']:.4f}" if dc else "--"; N["SigmaModFvb"] = f"{dv['sigma_model']:.4f}" if dv else "--"

for k, m in (("Inv", "invnet"), ("Px", "ms_px"), ("Ms", "ms")):
    for q, key, fmt in (("Mae", "mae_n", f4), ("Rmse", "rmse_n", f4), ("Ssim", "ssim_n", f4), ("MaeMs", "mae_ms", f0)):
        N[f"{k}{q}Cfb"] = fmt(stats(cfb, m, done_c, key)[0]); N[f"{k}{q}Fvb"] = fmt(stats(fvb, m, done_f, key)[0])
N["InvChiMedCfb"] = f0(med(cfb, "invnet", done_c, "chi2")); N["PxChiMedCfb"] = f2(med(cfb, "ms_px", done_c, "chi2"))
N["TrueChiMedCfb"] = f2(med(cfb, "invnet", done_c, "chi2_true"))
ch = [cfb["invnet"][g]["chi2"] for g in done_c if g in cfb.get("invnet", {})]
N["InvChiRangeCfb"] = f"{min(ch):.0f}--{max(ch):.0f}" if ch else "--"
b, p, _ = paired(cfb, "ms_px", done_c); N["PxBetterCfb"] = f0(b); N["PxPCfb"] = sci(p)
bf, pf, _ = paired(fvb, "ms_px", done_f)
walls = [cfb["ms_px"][g]["wall"] for g in done_c]
N["WallPerModel"] = f"about {np.median(walls)/60:.0f}\\,min (median, with six inversions sharing the GPU)" if walls else "--"

rep_c = test_log(f"{R}/invnet/cfb_test_log.txt"); rep_f = test_log(f"{R}/invnet/fvb_test_log_checkpoint.txt")
fin_f = test_log(f"{R}/invnet/fvb_test_log_model_120.txt")
for nm, rp in (("Cfb", rep_c), ("Fvb", rep_f)):
    N[f"RepMae{nm}"], N[f"RepRmse{nm}"], N[f"RepSsim{nm}"] = (f4(rp["mae"]), f4(rp["rmse"]), f4(rp["ssim"])) if rp else ("--",) * 3
fin = json.load(open(f"{R}/invnet_final_metrics.json")) if os.path.exists(f"{R}/invnet_final_metrics.json") else {}
N["FinMaeCfb"] = f4(fin.get("cfb", {}).get("mae_n")); N["FinMaeFvb"] = f4(fin_f["mae"]) if fin_f else f4(fin.get("fvb", {}).get("mae_n"))
N["FvbSummary"] = (f"changes the MAE from {N['InvMaeFvb']} to {N['PxMaeFvb']} and the SSIM from {N['InvSsimFvb']} to {N['PxSsimFvb']}"
                   if done_f else "is reported in Section 5.5")
# ---- CurveVel-B: pre-registered validation (results/cvb_preregistration.json); endpoints from results/cvb_endpoints.json
cvb = load("cvb"); dz = json.load(open(f"{R}/cvb_design.json")); E = json.load(open(f"{R}/cvb_endpoints.json"))
TZ = [g for g in dz["test"] if g in cvb.get("ms_px", {})]
rz = test_log(f"{R}/invnet/cvb_test_log_checkpoint.txt"); fz = test_log(f"{R}/invnet/cvb_test_log_model_120.txt")
N["RepMaeCvb"], N["RepRmseCvb"], N["RepSsimCvb"] = f4(rz["mae"]), f4(rz["rmse"]), f4(rz["ssim"]); N["FinMaeCvb"] = f4(fz["mae"])
N["NtestCvb"] = str(len(TZ)); N["SigmaModCvb"] = f"{dz['sigma_model']:.4f}"
for k_, v_ in (("InvMaeCvb", f4(E["mae_inv_mean"])), ("PxMaeCvb", f4(E["mae_ref_mean"])), ("InvMaeMedCvb", f3(E["mae_inv_median"])), ("PxMaeMedCvb", f3(E["mae_ref_median"])),
               ("InvSsimCvb", f3(E["ssim_inv"])), ("PxSsimCvb", f3(E["ssim_ref"])), ("PxImprCvb", str(E["improved"])), ("PxPCvb", f2(E["wilcoxon_p"])),
               ("FlagMaeCvb", f4(E["mae_flagrule_mean"])), ("FlagMaeMedCvb", f3(E["mae_flagrule_median"])), ("InvChiMedCvb", f0(E["chi2_inv_median"])),
               ("PxChiMedCvb", f2(E["chi2_ref_median"])), ("TrueChiMedCvb", f2(E["chi2_true_median"])), ("NbadCvb", str(E["n_true_inconsistent"])),
               ("NflagCvb", str(E["n_flagged"])), ("NhitCvb", str(E["flagged_and_inconsistent"])), ("AlphaMaeCvb", "/".join(f3(x) for x in E["mae_fixed_alpha"])),
               ("AlphaWorseCvb", str(E["selected_worse_than_alpha03"])), ("DiscMaeCvb", f3(E["mae_discrepancy_1p5"])), ("RhoCvb", f2(E["rho_chi2true_vsurface"]))):
    N[k_] = v_
mi = np.array([cvb["invnet"][g]["mae_n"] for g in TZ]); mp = np.array([cvb["ms_px"][g]["mae_n"] for g in TZ]); ct = np.array([cvb["ms_px"][g]["chi2_true"] for g in TZ])
cp = np.array([cvb["ms_px"][g]["chi2"] for g in TZ]); ok = ct <= 2; miss = (~ok) & (cp <= 2)
from scipy.stats import wilcoxon
N["NokCvb"] = str(int(ok.sum())); N["OkInvMaeCvb"] = f3(mi[ok].mean()); N["OkPxMaeCvb"] = f3(mp[ok].mean())
N["OkInvMedCvb"] = f3(np.median(mi[ok])); N["OkPxMedCvb"] = f3(np.median(mp[ok])); N["OkImprCvb"] = str(int((mp < mi)[ok].sum())); N["OkPCvb"] = f3(wilcoxon(mi[ok], mp[ok]).pvalue)
N["BadInvMaeCvb"] = f3(mi[~ok].mean()); N["BadPxMaeCvb"] = f3(mp[~ok].mean()); N["BadWorseCvb"] = str(int((mp > mi)[~ok].sum()))
N["NmissCvb"] = str(int(miss.sum())); N["MissChiTrueCvb"] = f"{ct[miss].min():.2f}--{ct[miss].max():.2f}"; N["MissChiRefCvb"] = f"{cp[miss].min():.2f}--{cp[miss].max():.2f}"
ms_ = np.array([cvb["ms"][g]["mae_n"] for g in TZ]); N["MsMaeCvb"] = f4(ms_.mean()); N["MsImprCvb"] = str(int((ms_ < mi).sum()))

for k_ in ("AblationText", "NoiseText", "FvbText"):
    N.setdefault(k_, "\\textcolor{red}{[to be written from the executed results]}")

with open(f"{OUT}/numbers.tex", "w") as f:
    f.write("% written by make_numbers.py -- do not edit\n")
    for k, v in N.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---- tables
def row(by, m, gs, name):
    a = [stats(by, m, gs, k)[0] for k in ("mae_n", "rmse_n", "ssim_n", "mae_ms")]
    n = stats(by, m, gs, "mae_n")[1]
    c = med(by, m, gs, "chi2")
    return f"{name} & {f4(a[0])} & {f4(a[1])} & {f4(a[2])} & {f0(a[3])} & {f2(c) if c is not None and c < 100 else f0(c)} & {n} \\\\\n"

with open(f"{OUT}/tab_main.tex", "w") as f:
    f.write("\\begin{tabular}{lcccccc}\n\\toprule\nMethod & MAE & RMSE & SSIM & MAE (m/s) & $\\chi^2_\\nu$ & $n$ \\\\\n\\midrule\n")
    f.write(row(cfb, "invnet", done_c, "InversionNet"))
    f.write(row(cfb, "ms", done_c, "+ multistart (stage 1)"))
    f.write(row(cfb, "ms_px", done_c, "+ multistart + pixel (proposed)"))
    f.write("\\bottomrule\n\\end{tabular}\n")

sub = [g for g in SUB_C if g in cfb.get("ms_px", {})]
with open(f"{OUT}/tab_ablation.tex", "w") as f:
    f.write("\\begin{tabular}{lcccccc}\n\\toprule\nVariant (budget) & MAE & RMSE & SSIM & MAE (m/s) & $\\chi^2_\\nu$ & $n$ \\\\\n\\midrule\n")
    for m, nm in (("invnet", "InversionNet"), ("ms_l2", "Single-start FWI (24k)"), ("ms", "Multistart (24k)"), ("ms_long", "Multistart (33k)"),
                  ("px_only", "Pixel only (33k)"), ("ss_ms_px", "Single-start + pixel (33k)"), ("ms_px", "Multistart + pixel (33k)"), ("mean_ms", "Mean model + multistart (24k)"),
                  ("mean_ms_px", "Mean model + multistart + pixel (33k)")):
        f.write(row(cfb, m, sub, nm))
    f.write("\\midrule\n")
    for lev in ("5", "10"):
        for m, nm in ((f"noise{lev}_invnet", f"{lev}\\,\\% noise: InversionNet"), (f"noise{lev}_ms_px", f"{lev}\\,\\% noise: multistart + pixel")):
            f.write(row(cfb, m, sub, nm))
    f.write("\\bottomrule\n\\end{tabular}\n")

print(json.dumps({k: v for k, v in N.items() if "Text" not in k}, indent=0))
print("FVB paired:", bf, pf)
