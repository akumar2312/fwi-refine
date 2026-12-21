# fwi-refine: ground-truth-independent physics-based refinement of learned seismic velocity models

Code, notebooks and per-model results for the article

> A. Kumar, *Ground-truth-independent physics-based refinement of learned seismic velocity models*
> (submitted to Computers & Geosciences).

Networks such as InversionNet predict a velocity model from seismic data in milliseconds, but the prediction is not
required to explain the data. This repository refines the prediction by acoustic full-waveform inversion (FWI)
against the same data. The true model is never used, except to score the results.

1. **Stage 1, multistart:** a batched multiscale inversion (5 to 30 Hz) of 8 members in a bounded cosine basis
   centred on the prediction.
2. **Stage 2, pixel + TV:** a per-cell inversion with total-variation regularisation. Three weights are optimised
   concurrently, and the weight is chosen by receivers held out of the inversion. (In the article, a fixed
   weight of 0.3 did better than this selection; all three results are stored for every model.)
3. **Quality flag:** the reduced misfit χ²ᵥ of the result. Values well above 1 mean the solver cannot explain the
   data, and the refined model should not be trusted. The flag is incomplete: in the article it caught 16 of 24
   such failures, with one false alarm in 176 consistent models.

The solver is a differentiable finite-difference code in JAX. It is calibrated to reproduce the seismograms of
[OpenFWI](https://openfwi-lanl.github.io/), which were computed with a different code. All costs are counted in
shot solves, so variants are compared at equal budget.

## Repository layout

| Path | Content |
|---|---|
| `src/mfwi.py` | solver, data processing, parameterisation, batched L-BFGS, stage 1 (`run_method`), stage 2 (`pixel_stage`), metrics |
| `src/hybrid.py` | experiment driver: InversionNet predictions, modelling-error estimate, all compared variants, saving of every run |
| `src/fvb_train.py` | InversionNet training and testing on FlatVel-B with the official OpenFWI code (background job) |
| `src/cvb_pipeline.py` | CurveVel-B download, InversionNet training and testing (background job of notebook 06) |
| `examples/quickstart.py` | self-contained CPU demo, no data or network needed (about 7 min) |
| `notebooks/` | the executed notebooks that produced every number in the article (Google Colab, A100), with their outputs |
| `results/` | solver calibration, test-model lists, per-model results (JSON + NPZ) and InversionNet logs |
| `paper/` | scripts that regenerate the article's numbers, tables and figures from `results/` |
| `docs/USER_GUIDE.md` | inputs, outputs, options and expected behaviour |

## Installation

```bash
git clone https://github.com/akumar2312/fwi-refine.git
cd fwi-refine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # CPU; for an NVIDIA GPU: pip install -U "jax[cuda12]"
```

Python 3.10 or later. The refinement needs only JAX, NumPy and SciPy. Training and running InversionNet need
PyTorch and the official OpenFWI code. The notebooks clone OpenFWI at a fixed commit.

## Quickstart (CPU, no data needed)

```bash
python examples/quickstart.py
```

It builds a faulted three-layer model and simulates its data. A blurred and biased copy of the model stands in for
the network prediction, and the script refines it in both stages. Expected output, about 7 min on a laptop CPU:

```
starting model               MAE   94.0 m/s   SSIM 0.874   chi2     87.63
after stage 1 (multistart)   MAE   67.2 m/s   SSIM 0.879   chi2     16.43
after stage 2 (pixel + TV)   MAE   54.1 m/s   SSIM 0.910   chi2      1.77
true model                   MAE    0.0 m/s   SSIM 1.000   chi2      1.00
```

The demo simulates its data with the same solver that inverts it (an "inverse crime"), and it uses a reduced
absorbing layer, record length and budget. The article uses the OpenFWI seismograms and the full settings.

## Reproducing the article

**From the stored results (a few seconds, no GPU):**

```bash
cd paper
python make_numbers.py      # numbers.tex, tab_main.tex, tab_ablation.tex from results/
python make_figures.py      # scatter figure from results/; the example figure also needs the OpenFWI labels
```

To draw the example figure, set `FWI_REFINE_ROOT` to a folder that contains `results/` and `data/openfwi/` with the
OpenFWI files.

**From scratch (Google Colab with an A100 GPU, data kept in Google Drive):** run the notebooks in order.

| Notebook | What it does | Time (A100) |
|---|---|---|
| `01_download_openfwi` | downloads CurveFault-B and FlatVel-B with the official split into Drive | download-bound |
| `02_solver_calibration` | calibrates wavelet delay, amplitude, source and receiver depth, stencil and boundary against OpenFWI seismograms, writes `results/calib.json` | minutes |
| `03_inversionnet_curvefault_b` | trains and tests InversionNet on CurveFault-B with the official code and settings | about 2 h |
| `04_refinement_curvefault_b` | predictions, modelling-error estimate, 100 random test models, ablations and noise tests (220 refinements), summary | about 10 h |
| `05_inversionnet_and_refinement_flatvel_b` | trains InversionNet on FlatVel-B and refines 50 random test models plus ablations | about 2 h training + 3.5 h refinement |
| `06_reviewer_analyses_curvevel_b` | single-start + TV ablation, solver-mismatch check, and the pre-registered CurveVel-B validation (protocol in `results/cvb_preregistration.json`, written before the data were downloaded) | 2.6 h ablation + 2.2 h training + 3 h refinement |

The notebooks expect the repository's `src/` in `MyDrive/fwi_refine/code/`. Data go to `MyDrive/fwi_refine/data/`
and results to `MyDrive/fwi_refine/results/`. Every refinement is saved as soon as it finishes, and runs that are
already finished are skipped on restart.

**Trained networks.** The InversionNet weights used in the article (final epoch, for CurveFault-B, FlatVel-B and
CurveVel-B) are archived on Zenodo: https://doi.org/10.5281/zenodo.25460013 (`inversionnet_curvefault_b.pth`,
`inversionnet_flatvel_b.pth`, `inversionnet_curvevel_b.pth`). They are needed only to recompute predictions. The
stored results already contain each prediction as the `invnet` run.

## Results format

`results/hyb_cfb/` (CurveFault-B), `results/hyb_fvb/` (FlatVel-B) and `results/hyb_cvb/` (CurveVel-B) contain one pair of files per run,
`{variant}__{family}{index}.json` (metrics and settings) and `.npz` (the velocity model `v`, in m/s, 70 x 70). The
index is the position in the OpenFWI validation split (file = index // 500, sample = index % 500). The variants and
the JSON fields are described in [docs/USER_GUIDE.md](docs/USER_GUIDE.md). The test models are listed in
`results/{family}_design.json`. The CurveVel-B endpoints are in `results/cvb_endpoints.json`, and the
solver-mismatch check (amplitude scale, time shift, early and late residuals of each true model) in
`results/solver_check_{cfb,fvb}.json`.

## License

MIT, see [LICENSE](LICENSE). OpenFWI data and code are subject to their own licenses.
