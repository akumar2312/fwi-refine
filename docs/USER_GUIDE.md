# User guide

## 1. Concepts

| Term | Meaning |
|---|---|
| shot solve | one forward or one adjoint wave-equation simulation for one source; the unit of cost and of every budget |
| reference band | 3–30 Hz; the band in which misfits are reported and the pixel stage operates |
| σ | data standard deviation, √(σ_noise² + σ_model²); σ_model is the solver's modelling error relative to the data-generating code |
| χ²ᵥ | reduced misfit 2J/N on the training receivers; ≈ 1 means that the data are explained to the noise level |
| held-out receivers | every fifth receiver (indices 2, 7, 12, …); never used by an optimiser, only to select the TV weight |

## 2. Python interface (`src/mfwi.py`)

### Solver and engine
```python
S = M.Solver(nz=70, nx=70, dx=10.0, dt=1e-3, nt=1000, f0=15.0, t0=0.073, src_x=(0, 17, 34, 52, 69),
             src_z=1, rec_z=1, npad=100, amp=..., order=4, fs=False)
eng = M.Engine(S, dec=4, fmax_ref=30.0)
d = S.fwd(v, S.src_x)            # (n_sources, nt, n_receivers) pressure at the receiver row
```
- `v` is a velocity array (nz, nx) in m/s. Stability requires vmax·dt/dx < 0.6, which is checked.
- `npad` is the width of the absorbing (damping) layer. `fs=True` would add a free surface; the OpenFWI calibration
  uses `False`.
- The calibrated values for OpenFWI are in `results/calib.json`. `src/hybrid.py` passes them to `Solver`.
- `eng.solves` counts shot solves.

### Problem
```python
pb = M.Problem(eng, d_raw, sigma_model, noise_frac=0.01, fmin=3.0, v_init=v0, seed=0)
```
- **Inputs**
  - `d_raw`: the recorded data at the solver's sampling, (5, 1000, 70) for OpenFWI.
  - `sigma_model`: the modelling error in processed data units. Estimate it with `hybrid.sigma_model` on true models
    of training data. Use 0 for synthetic tests with the same solver.
  - `noise_frac`: Gaussian noise added to the processed data, as a fraction of their RMS. It is fixed by `seed`.
  - `v_init`: the starting model, for example the network prediction, in m/s. Clip it to [1450, 4650].
- **Useful attributes and methods**
  - `pb.chi2_of_v(v)`: χ²ᵥ of any model.
  - `pb.sigma`, `pb.w_tr`, `pb.w_val`: σ and the training and held-out receiver masks.

### Stage 1
```python
out = M.run_method(pb, "multistart", v_true_or_None_for_metrics, seed=0, cfg=dict(budget=24000))
```
- **Methods**
  - `"multistart"`: 8 members, the polish of the best member with the last 20 % of the budget.
  - `"ms_l2"`: a single start from `v_init` with no polish.
- **`cfg` keys**
  - `budget` (shot solves).
  - `P`: the number of members (8).
  - `init_sd`: the standard deviation of the random members (0.5).
  - `polish_frac` (0.8).
  - `refine_iters`: L-BFGS iterations per call (5).
- **Bands** (default): upper limits 5, 7, 10, 14, 20 and 30 Hz, with cosine basis sizes K = 8, 8, 16, 16, 24, 24 per
  dimension. Pass `bands=` and `levels=` to `Problem` to change them.
- **Output** (dict)
  - `v`: the selected model.
  - `chi2`: its χ²ᵥ.
  - `E_val`: its held-out misfit.
  - `all_v`: the final members.
  - `solves`, `wall`.
  - `rmse`, `ssim`: computed only if a true model was passed; it is not used by the inversion.

### Stage 2
```python
v, info = M.pixel_stage(pb, out["v"], alphas=(0.03, 0.1, 0.3), budget=9000, eps=10.0)
```
- **Objective** for each α: J_data(v) + λ_α · TV_ε(v), with λ_α = α · J_data(v_start) / TV_ε(v_start).
- **Returned model:** the candidate with the smallest held-out misfit.
- **`info`**
  - `V`: all candidates.
  - `chi2`: χ²ᵥ of each candidate.
  - `E_val`: held-out misfit of each candidate.
  - `pick`: the index of the returned candidate.
  - `alphas`, `lam`.
  - `chi2_start`: χ²ᵥ of the starting model.

### Quality flag
Refined models with χ²ᵥ > 2 should be treated as unreliable: the solver could not explain the data, so the model may
contain the solver's error. In the article this flag was evaluated after the fact. It caught 9 of the 11 FlatVel-B
models whose true model also had χ²ᵥ > 2, and no consistent model.

## 3. Experiment driver (`src/hybrid.py`)

`Bench(fam, calib, loc, pairs, VP, VT, out, sigma_model, v_mean)` holds one OpenFWI family.
- **Constructor arguments**
  - `VP`, `VT`: network predictions and true models.
  - `loc`: a local data folder.
  - `out`: the results folder.
- **`bench.run(kind, g)`** runs one variant on validation model `g`:

| kind | variant | budget (shot solves) | saved runs |
|---|---|---|---|
| `main` | InversionNet start, stage 1 + stage 2 | 24 000 + 9 000 | `invnet`, `ms`, `ms_px` |
| `ms_l2` | single-start stage 1 | 24 000 | `ms_l2` |
| `ss_px` | single-start stage 1, then stage 2 | 24 000 + 9 000 | `ss_ms`, `ss_ms_px` |
| `ms_long` | multistart with the full budget | 33 000 | `ms_long` |
| `px_only` | stage 2 directly from the prediction | 33 000 | `px_only` |
| `mean` | stages 1 + 2 from the mean training model (no deep learning) | 33 000 | `mean_ms`, `mean_ms_px` |
| `noise5`, `noise10` | 5 % / 10 % noise: network on noisy data, then stages 1 + 2 | 33 000 | `noiseX_invnet`, `noiseX_ms`, `noiseX_ms_px` |

`run_jobs(bench, jobs, workers=6)` runs a list of `(kind, g)` jobs concurrently on one GPU.

## 4. Output files

Each run writes `{tag}__{family}{g}.npz` (`v`: model in m/s; `v_ms` for `ms_px`: the stage-1 model) and
`{tag}__{family}{g}.json`.

**JSON fields:**

| Field | Meaning |
|---|---|
| `mae_n`, `rmse_n`, `ssim_n` | OpenFWI metrics on velocities normalised by (v − 3000)/1500 |
| `mae_ms`, `rmse_ms` | the same errors in m/s |
| `start_*` | the same metrics for the starting model of the run |
| `chi2` | χ²ᵥ of the result |
| `chi2_true` | χ²ᵥ of the true model, a check of the solver's fidelity on that model |
| `alpha` | the selected TV weight (`ms_px`, `px_only`) |
| `mae_all`, `chi2_all`, `E_val_all` | the same quantities for every TV candidate |
| `solves` | shot solves used |
| `wall` | wall time (s) |

## 5. Expected behaviour

**On CurveFault-B** (100 random test models):

| | MAE | SSIM | median χ²ᵥ |
|---|---|---|---|
| InversionNet | 0.170 | 0.589 | 294 |
| Refined | 0.123 | 0.765 | 1.10 |

92 % of models improve. A refinement takes about 14 min on an A100, with six models sharing the GPU.

**On FlatVel-B**, the network is already accurate, with median χ²ᵥ ≈ 19.
- Where the solver explains the true model, refinement halves the median error.
- Where it does not (χ²ᵥ of the true model > 2), refinement can be much worse than the prediction. The χ²ᵥ flag
  identifies most of these cases.

**Typical failure modes:**
- A modelling error larger than `sigma_model`, as in the FlatVel-B case above.
- A starting model whose structure is offset by more than about half a wavelength.

**Applying the code to other data** needs:
1. a solver calibration for the new acquisition;
2. an estimate of `sigma_model`;
3. a network trained for that acquisition.
