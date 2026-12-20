"""Quickstart: refine an inaccurate velocity model by the two-stage refinement, on a CPU, in a few minutes.

No OpenFWI data and no trained network are needed. A synthetic faulted model plays the role of the true model,
its seismograms are simulated with our own solver (so this demo commits the "inverse crime"; the paper uses the
OpenFWI seismograms, which come from another code), and a smoothed, biased copy of the true model stands in for
the network prediction. The grid matches OpenFWI (70 x 70 cells of 10 m); the absorbing layer, recording time and
budgets are reduced so that the demo runs on a CPU.

Run from the repository root:  python examples/quickstart.py
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import mfwi as M

# --- acquisition: 5 sources and 70 receivers at the surface, 15 Hz Ricker (as OpenFWI), shorter record for speed
solver = M.Solver(nt=600, nseg=25, npad=30, t0=0.073, amp=100.0, src_z=1, rec_z=1)
eng = M.Engine(solver)

# --- "true" model: three layers cut by a dipping fault
z, x = np.mgrid[0:70, 0:70]
throw = np.where(x > 35 + 0.4 * (z - 35), 8, 0)
zz = z - throw
v_true = np.select([zz < 18, zz < 42], [2000.0, 2900.0], 3800.0).astype(np.float32)

# --- stand-in for the network prediction: blurred, with a velocity bias in the middle layer
from scipy.ndimage import gaussian_filter
v_pred = gaussian_filter(v_true, 2.5) + np.where((zz >= 18) & (zz < 42), 180.0, 0.0)
v_pred = np.clip(v_pred, 1450, 4650).astype(np.float32)

# --- observed data (raw simulation); Problem filters to 3-30 Hz, adds 1 % noise and holds out every 5th receiver
d_obs = np.asarray(solver.fwd(v_true, solver.src_x))
pb = M.Problem(eng, d_obs, sigma_model=0.0, noise_frac=0.01, v_init=v_pred, seed=0)


def report(name, v):
    m = M.model_metrics(v, v_true, v_pred)
    print(f"{name:28s} MAE {np.mean(np.abs(v - v_true)):6.1f} m/s   SSIM {m['ssim']:.3f}   chi2 {pb.chi2_of_v(v):9.2f}")


t = time.time()
report("starting model", v_pred)
# stage 1: multistart, multiscale inversion in the bounded cosine basis (8 members, member 0 = starting model)
o = M.run_method(pb, "multistart", v_true, cfg=dict(budget=2400))
report("after stage 1 (multistart)", o["v"])
# stage 2: pixel-level inversion with total variation; three weights in parallel, picked by held-out receivers
v, info = M.pixel_stage(pb, o["v"], alphas=(0.03, 0.1, 0.3), budget=900)
report("after stage 2 (pixel + TV)", v)
print(f"alpha picked by held-out receivers: {info['alphas'][info['pick']]}   shot solves: {eng.solves}   wall: {time.time() - t:.0f} s")
report("true model", v_true)

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(11, 3), constrained_layout=True)
    for a, (vv, title) in zip(ax, ((v_true, "true"), (v_pred, "starting model"), (o["v"], "stage 1"), (v, "stage 2"))):
        h = a.imshow(vv, cmap="viridis", vmin=1500, vmax=4500, extent=(0, 0.7, 0.7, 0)); a.set_title(title); a.set_xlabel("x (km)")
    ax[0].set_ylabel("depth (km)"); fig.colorbar(h, ax=ax, label="velocity (m/s)", shrink=0.8)
    fig.savefig("quickstart.png", dpi=120); print("figure written to quickstart.png")
except ImportError:
    pass
