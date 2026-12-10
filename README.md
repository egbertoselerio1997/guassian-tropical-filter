# Gaussian tropical filter for wastewater treatment plant inflow forecasting

This repository contains the implementation of the Gaussian tropical filter, data acquisition scripts and
experimental workflows for wastewater treatment plant inflow forecasting. It enables model fitting, benchmarking
and evaluation using openly available data.

## Model overview

The Gaussian tropical filter (GTF) forecasts the hourly inflow of a wastewater treatment plant (WWTP) at lead times
of 1 to 12 hours. A latent pre-throttle flow combines a dry-weather pattern, rain routed through a non-negative
dictionary of impulse responses, a stochastic runoff gain that reverts to an antecedent-wetness index and residual
states. Min-plus (tropical) operators represent the plant throttle with a soft crest, a finite upstream backlog and a
surface depression queue. The filter propagates Gaussian moments through these operators in closed form. It applies a
Kalman update in hours below the throttle and a censored (Tobit) update in hours at the throttle. A trust-region
least-squares solver learns all parameters end to end by minimising the multi-step forecast error of the filter. The
fit uses no random numbers.

The repository implements and evaluates two main configurations of the GTF.

| Model | Code variant | Class in `src/gtf/model.py` | Parameters | Content |
| --- | --- | --- | --- | --- |
| GTF-S | `gtfws` | `GTFSForecaster` | 61 | static configuration with the dry-weather pattern on the recorded clock |
| GTF-A | `g3_aps` | `GTF3Forecaster` | 68 | GTF-S plus a civil-clock dry-weather pattern, amplitude and phase states of the diurnal pattern and a slow-runoff gain |

The base GTF (variant `gtf2`, class `GTFForecaster`) and the variants `gtfwa`, `gtfwa_c` and `gtfwao` are the
warm-start stages that lead to GTF-S. The registry [experiments/variants.py](experiments/variants.py) defines every
variant, the matched ablations, the warm starts and the throttle capacities.

## Case studies and data licences

| Case | Code | Series | Source | Licence | Download script |
| --- | --- | --- | --- | --- | --- |
| Köln-Weiden WWTP, Germany | `koeln` | WWTP inflow [l/s] and rain rate, 15 min, 2017–2019 | Zenodo, doi [10.5281/zenodo.6992694](https://doi.org/10.5281/zenodo.6992694) | CC BY 4.0 | `scripts/get_koeln.py` |
| Bellinge, Odense, Denmark | `bellinge`, `bellinge20` | WWTP inlet water level [mm], 1 min, and two rain gauges, 2015–2020 | DTU Data (Pedersen et al. 2021), doi [10.11583/DTU.12509249](https://doi.org/10.11583/DTU.12509249) (sensors) and [10.11583/DTU.12509774.v2](https://doi.org/10.11583/DTU.12509774.v2) (rain gauges) | CC BY 4.0 | `scripts/get_bellinge.py` |
| Fehraltorf WWTP, Switzerland | `fehraltorf` | WWTP inflow [l/s], 10 min, and rain gauge r02, 1 min, 2016–2019 | Eawag Urban Water Observatory, doi [10.25678/000991](https://doi.org/10.25678/000991) | package CC0, inflow series CC BY 4.0 | `scripts/get_fehraltorf.py` |

The download scripts store the files in `data/raw` and verify their SHA-256 digests. The downloads take about
430 MB. The loaders in [src/gtf/data.py](src/gtf/data.py) aggregate every series to right-labelled hourly values and
cache the Bellinge and Fehraltorf series in `data/interim` on first use. The raw data are not part of this repository.

## Repository layout

```text
.
├── pyproject.toml, uv.lock, .python-version   Python 3.12 environment managed by uv
├── scripts/
│   ├── get_koeln.py          Köln-Weiden download
│   ├── get_bellinge.py       Bellinge download
│   ├── get_fehraltorf.py     Fehraltorf download
│   └── net.py                HTTP session that uses the system certificate store
├── src/gtf/
│   ├── data.py               hourly loaders and the sealed test starts
│   ├── harness.py            splits, leakage-free targets, scores, Diebold-Mariano test, flow regimes
│   ├── routing.py            rain routing dictionary, dry-weather basis, civil clock, stage-1 initial values
│   ├── filter.py             Numba Gaussian tropical filter with five states (GTF-S)
│   ├── filter_g.py           general seven-state engine (GTF-A)
│   ├── filter_r.py           filter with routed rain-input error (development variant gtfr, imported by model.py)
│   ├── model.py              forecasters and end-to-end least-squares learning
│   ├── sota.py               tuned competitors and their feature sets
│   └── baselines.py          lag-feature helpers used by sota.py
└── experiments/
    ├── variants.py           variant registry, capacities and warm starts
    ├── run_gtf.py            fits and scores one GTF variant
    ├── batch.py              runs several GTF fits in parallel subprocesses
    ├── sota_dev.py           tunes, fits and scores the competitors
    ├── profile_cap.py        throttle-capacity profile
    ├── check_filter.py       synthetic checks of the filter (Kalman limit, Tobit step)
    └── check_filter_g.py     equivalence checks of the GTF-A engine on the fitted models
```

The full reproduction creates the folders `data/` and `results/` in the repository root. Git ignores both.

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/). The command `uv sync` creates `.venv` and installs the locked
  dependencies of `uv.lock`.
- About 450 MB of disk space for the raw data and several GB for `results/`. Only the full reproduction needs them.

## Full reproduction

The full pipeline downloads the data, fits the models, tunes the competitors and scores all evaluation blocks. Run all commands from the repository root. The commands work in bash and in PowerShell.
The only exception is the environment variable `SOTA_CLOCK`, and steps 5 and 8 give both forms.

### Step 1. Set up the environment and download the data

```bash
uv sync
uv run python scripts/get_koeln.py
uv run python scripts/get_bellinge.py
uv run python scripts/get_fehraltorf.py
```

### Step 2. Profile the throttle capacities (optional)

The capacities in `variants.CAP` are fixed at 695 l/s for Köln-Weiden, 515 mm for Bellinge and 150 l/s for
Fehraltorf. Each value minimises the training loss of the base GTF over a grid on the development training block. The
validation block plays no part in this choice. The following commands recompute the profiles and print the training
RMSE for each capacity.

```bash
uv run python experiments/profile_cap.py koeln 680,695,708,720,735
uv run python experiments/profile_cap.py bellinge 460,475,490,500,515,530,550
uv run python experiments/profile_cap.py fehraltorf 130,135,140,145,150,155,160,165,170
```

The original Bellinge grid spanned 460 to 550 mm, and the Bellinge command above samples that range.

### Step 3. Fit GTF-S and GTF-A on the development blocks

The phase `dev` fits each model on the training block and scores it on the validation block. Each variant after
`gtf2` starts from the fitted model of its parent in `results/models`. The chain therefore runs one variant at a time,
with the three cases in parallel.

```bash
uv run python experiments/batch.py koeln,bellinge,fehraltorf gtf2 3 dev
uv run python experiments/batch.py koeln,bellinge,fehraltorf gtfwa 3 dev
uv run python experiments/batch.py koeln,bellinge,fehraltorf gtfwa_c 3 dev
uv run python experiments/batch.py koeln,bellinge,fehraltorf gtfwao 3 dev
uv run python experiments/batch.py koeln,bellinge,fehraltorf gtfws 3 dev
uv run python experiments/batch.py koeln,bellinge,fehraltorf g3_aps 3 dev
```

The command `batch.py CASES VARIANTS N_JOBS PHASE` runs `run_gtf.py CASE VARIANT PHASE` for every pair of case and
variant in up to `N_JOBS` parallel subprocesses. It prints the summary line of each fit and writes the full log to
`results/logs`. A call with several variants and more than one job starts them together, so such a call suits
independent variants only. The command `uv run python experiments/run_gtf.py koeln gtfws dev` fits a single variant
after its parent exists.

### Step 4. Run the matched ablations

Every ablation variant is re-optimised from the stated optimum with the same budget as its matched control. The
variants within each of the following calls are independent of each other.

```bash
uv run python experiments/batch.py koeln,bellinge,fehraltorf g3_c,g3_civ,g3_ap,g3_slow 8 dev
uv run python experiments/batch.py koeln,bellinge,fehraltorf aabl_c,aabl_rec,aabl_noamp,aabl_noph,aabl_noslow 8 dev
uv run python experiments/batch.py koeln,bellinge,fehraltorf fabl_c,fabl_nosurf,fabl_om0,fabl_nowet,fabl_noalpha,fabl_nok,fabl_s1beta,fabl_noB,fabl_spill,fabl_lin 8 dev
```

| Group | Start | Variants in each ablation group |
| --- | --- | --- |
| A, forward additions to GTF-S | GTF-S optimum | `g3_c` matched control on the recorded clock, `g3_civ` civil clock, `g3_ap` civil clock with amplitude and phase states, `g3_slow` civil clock with slow-runoff gain, `g3_aps` all three (GTF-A from step 3) |
| B, leave-one-out from GTF-A | GTF-A optimum | `aabl_c` matched control, `aabl_rec` recorded clock, `aabl_noamp` no amplitude state, `aabl_noph` no phase state, `aabl_noslow` no slow-runoff gain |
| C, shared core mechanisms | GTF-S optimum | `fabl_c` matched control, `fabl_nosurf` no surface queue, `fabl_om0` hard throttle, `fabl_nowet` no wetness target, `fabl_noalpha` linear rain input, `fabl_nok` deterministic runoff gain, `fabl_s1beta` stage-1 routing gains, `fabl_noB` unbounded backlog, `fabl_spill` no backlog, `fabl_lin` no throttle (linear Kalman filter) |

### Step 5. Tune the competitors on the development blocks

The six competitors are LightGBM, XGBoost, CatBoost, LightGBM with the stage-1 physical demand as extra features
(LightGBM+phys), a multilayer perceptron (MLP) and a sequence-to-sequence LSTM. They receive the same rain and inflow
information as the GTF. In development they also receive the civil-clock calendar of GTF-A, which the variable
`SOTA_CLOCK=civil` selects. The competitors do not depend on the GTF fits, so steps 3 to 5 can run concurrently. The
bash form sets the variable for one command.

```bash
SOTA_CLOCK=civil uv run python experiments/sota_dev.py koeln lgbm,xgb,cat,lgbm_phys,mlp,lstm dev
SOTA_CLOCK=civil uv run python experiments/sota_dev.py bellinge lgbm,xgb,cat,lgbm_phys,mlp,lstm dev
SOTA_CLOCK=civil uv run python experiments/sota_dev.py fehraltorf lgbm,xgb,cat,lgbm_phys,mlp,lstm dev
```

The PowerShell form sets the variable for the session and removes it afterwards.

```powershell
$env:SOTA_CLOCK = "civil"
uv run python experiments/sota_dev.py koeln lgbm,xgb,cat,lgbm_phys,mlp,lstm dev
uv run python experiments/sota_dev.py bellinge lgbm,xgb,cat,lgbm_phys,mlp,lstm dev
uv run python experiments/sota_dev.py fehraltorf lgbm,xgb,cat,lgbm_phys,mlp,lstm dev
Remove-Item Env:SOTA_CLOCK
```

All tuning uses only the fitting block. An inner time-ordered split holds out the last 25% of the fitting block, and
the selected settings are refitted on the whole fitting block. Optuna's TPE sampler tunes LightGBM with 40 trials,
XGBoost with 30, CatBoost with 15 and LightGBM+phys with 30. A grid search tunes the MLP and the LSTM. The script
merges the forecasts into `results/sota/{case}_{phase}_civ_preds.npz` and the selected settings and run times into
`results/sota/{case}_{phase}_civ.json`. A run without `SOTA_CLOCK` uses the recorded clock and writes files without
the `_civ` tag.

### Step 6. Run the first sealed test (GTF-S)

The phase `test` refits each model on all data before the test start and scores the sealed test block. The first
sealed test evaluates GTF-S on Köln-Weiden 2019 and Bellinge 2018–2019 against competitors on the recorded clock.
Leave `SOTA_CLOCK` unset for this step.

```bash
uv run python experiments/batch.py koeln,bellinge gtf2 2 test
uv run python experiments/batch.py koeln,bellinge gtfwa 2 test
uv run python experiments/batch.py koeln,bellinge gtfwa_c 2 test
uv run python experiments/batch.py koeln,bellinge gtfwao 2 test
uv run python experiments/batch.py koeln,bellinge gtfws 2 test
uv run python experiments/sota_dev.py koeln lgbm,xgb,cat,lgbm_phys,mlp,lstm test
uv run python experiments/sota_dev.py bellinge lgbm,xgb,cat,lgbm_phys,mlp,lstm test
```

### Step 7. Evaluate GTF-A on the Köln-Weiden block of the first test

The supplementary evaluation fits GTF-A on the Köln-Weiden block of the first test. It reuses the recorded-clock
competitors of step 6.

```bash
uv run python experiments/batch.py koeln g3_aps,g3_aps_dw 2 test
```

A test refit of GTF-A has two starts. The variant `g3_aps` starts from the test-phase GTF-S fit, and `g3_aps_dw`
starts from the development fit of GTF-A. For evaluation, select the start with the lower loss on the fitting block. This selection rule was fixed before the second sealed test and uses no test data.

### Step 8. Run the second sealed test (GTF-A)

The second sealed test evaluates GTF-A on Fehraltorf from October 2018 to September 2019 and on Bellinge from January
to October 2020. The case `bellinge20` fits on Bellinge 2015–2019, and its start `g3_aps_dw` comes from the Bellinge
development fit (`variants.DEV_OF`). The test also refits GTF-S on both blocks for comparison.

```bash
uv run python experiments/batch.py fehraltorf,bellinge20 gtf2 2 test
uv run python experiments/batch.py fehraltorf,bellinge20 gtfwa 2 test
uv run python experiments/batch.py fehraltorf,bellinge20 gtfwa_c 2 test
uv run python experiments/batch.py fehraltorf,bellinge20 gtfwao 2 test
uv run python experiments/batch.py fehraltorf,bellinge20 gtfws 2 test
uv run python experiments/batch.py fehraltorf,bellinge20 g3_aps,g3_aps_dw 4 test
SOTA_CLOCK=civil uv run python experiments/sota_dev.py fehraltorf lgbm,xgb,cat,lgbm_phys,mlp,lstm test
SOTA_CLOCK=civil uv run python experiments/sota_dev.py bellinge20 lgbm,xgb,cat,lgbm_phys,mlp,lstm test
```

PowerShell sets `$env:SOTA_CLOCK = "civil"` before the two competitor runs, as in step 5.

### Step 9. Run the numerical checks

```bash
uv run python experiments/check_filter.py
uv run python experiments/check_filter_g.py
```

The script `check_filter.py` uses seeded synthetic data and needs no downloads. It compares the filter in the linear
limit with an independent Kalman filter and compares one censored update with Monte Carlo moments. The script
`check_filter_g.py` needs the development fits of GTF-S from step 3. It confirms that the seven-state engine of GTF-A
reproduces GTF-S when the surface gains or the adaptive states are switched off. The expected output follows.

```text
linear limit (C = inf): max |GTF - Kalman| = 5.68e-14
Tobit step: E[S] filter 21.156 vs Monte Carlo 21.154; E[k] filter 0.0100 vs Monte Carlo 0.0100 (1489927 censored draws)
koeln max |diff| 1.1368683772161603e-13 nan pattern equal True
koeln beta_F = 0 vs nested model without surface queue max |diff| 0.0
koeln GTF-A forecaster (recorded clock, no adaptive states) vs GTF-S max |diff| 7.73070496506989e-11
bellinge max |diff| 0.0 nan pattern equal True
bellinge beta_F = 0 vs nested model without surface queue max |diff| 0.0
bellinge GTF-A forecaster (recorded clock, no adaptive states) vs GTF-S max |diff| 2.334559212613385e-10
```

## Evaluation protocol

| Case | Training block (phase `dev`) | Validation block (phase `dev`) | Sealed test block (phase `test`) | Evaluation |
| --- | --- | --- | --- | --- |
| `koeln` | 2017 | 2018 | 2019 | first sealed test (GTF-S) and supplementary evaluation (GTF-A) |
| `bellinge` | 2015–2016 | 2017 | 2018–2019 | first sealed test (GTF-S) |
| `fehraltorf` | 2016-04-05 to 2017-09-30 | 2017-10-01 to 2018-09-30 | 2018-10-01 to 2019-09-30 | second sealed test (GTF-A) |
| `bellinge20` | 2015–2017 | 2018–2019 | 2020-01-01 to 2020-10-12 | second sealed test (GTF-A) |

The test phase fits each model on the training and validation blocks together. [src/gtf/data.py](src/gtf/data.py)
fixes the test starts in `TEST_START`, and [src/gtf/harness.py](src/gtf/harness.py) fixes the validation starts in
`SPLITS`. Every model issues a forecast each hour for the leads of 1 to 12 hours. The function
`harness.no_leak_targets` removes every fitting target at or after the start of the evaluation block, so no fit sees
an evaluation value. The scores use a common mask of issue times and leads for all models. The evaluation metrics include the
lead-averaged RMSE and MAE, the pooled Nash–Sutcliffe efficiency (NSE), the RMSE per lead and Diebold–Mariano tests
on the squared and the absolute loss with a Bartlett HAC variance.

## Experiment outputs

| Path | Content |
| --- | --- |
| `results/gtf_runs.jsonl` | one JSON record per GTF fit with case, phase, variant, run time, function evaluations, fitting RMSE and evaluation scores; the last record of a case, phase and variant counts |
| `results/preds/{case}_{phase}_{variant}.npy` | GTF forecast matrix with one row per hour of the series and one column per lead |
| `results/models/{case}_{phase}_{variant}.pkl` | fitted GTF model, read by the warm starts and `check_filter_g.py` |
| `results/sota/{case}_{phase}[_civ]_preds.npz` | competitor forecast matrices, one array per competitor |
| `results/sota/{case}_{phase}[_civ].json` | selected competitor settings and run times |
| `results/logs/{case}_{phase}_{variant}.txt` | log of each fit started by `batch.py` |

## Determinism and run time

The GTF fit is deterministic. Runs on other hardware or library builds can differ in the last digits because the
order of floating-point operations can change. The competitors fix the seed 0 for Optuna's TPE sampler, the
gradient-boosting libraries and PyTorch. Multithreaded tree building and PyTorch training can still differ slightly
between runs, so a rerun reproduces the competitor scores closely but not always to the last digit. The experiment outputs record the measured run times. The GTF chain to GTF-A took between 0.4 and
2.3 hours per case and block, and the six competitors together took between 3 and 11 hours per block.
