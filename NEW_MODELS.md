# Added models

This replica of [UNKN-Lab/supply-graph-diagnostic](https://github.com/UNKN-Lab/supply-graph-diagnostic) adds the following for daily product-level sales orders on SG-24:

- a **calendar pipeline** that fixes calendar features in every XGBoost variant and runs the paper's full framework on them;
- **Chronos-2 v2**, compared with `xgb_calendar`;
- zero-shot foundation models in the paper's original pipeline;
- a graph-model study.

## Quick start (Windows and macOS)

Use Python 3.10-3.12. Run these from the repository root right after cloning.

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-chronos.txt
```

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-chronos.txt
```

Then, on either system:

```bash
python experiments/smoke_test_models.py --calendar-only # about 2 minutes; calendar pipeline + Chronos-2 v2 on a tiny slice
python experiments/run_calendar_audit_experiment.py     # calendar pipeline, full framework (long)
python experiments/run_chronos2_calendar_experiment.py  # Chronos-2 v2 against xgb_calendar (long; GPU recommended)
```

Notes:

- The runners set the output folder and `PYTHONUTF8` themselves, so no environment variables are needed.
- The first Chronos-2 run downloads `amazon/chronos-2` from Hugging Face. It is public, so no login is needed.
- On Windows, `pip install torch` gives a CPU build. For an NVIDIA GPU, install the CUDA build from pytorch.org first. Chronos-2 picks CUDA, then Apple MPS, then CPU automatically.

Everything is scored on exactly the same product-origin-target rows, chronological split, tabular-selected lag windows, and seeds as the paper's models. It is all evaluated with the paper's own paired date-block inference and error-profile code. The paper's code, data, and archived evidence are unchanged. The one exception is an optional output-folder override (`FOCUSED_AUDIT_OUT` in `src/focused_audit/common.py`); with the variable unset, the paper's location is used.

## 1. Zero-shot foundation models (paper pipeline)

| Model | What it is | Graph input |
|---|---|---|
| `chronos2` | Zero-shot Chronos-2 with operation and calendar covariates | none |
| `tabpfn_ts` | Zero-shot TabPFN-TS with calendar covariates | none |

- **`chronos2`** is [Chronos-2](https://arxiv.org/abs/2510.15821) (`amazon/chronos-2`), a pretrained transformer used zero-shot.
  - Inputs: sales history, the past-only production, delivery, and factory-issue series, and the known-future calendar.
  - Independent and cross-learning modes are chosen per horizon on validation MAE.
  - The point forecast is the 0.5 quantile. The model is deterministic, so seeds 0-2 replicate the same forecast.
- **`tabpfn_ts`** is [TabPFN-TS](https://arxiv.org/abs/2501.02945) with the TabPFN-v2 regressor (a pretrained transformer), run zero-shot and locally.
  - Inputs: sales history plus the known-future holiday covariates. TabPFN-TS cannot use past-only covariates.
  - It runs once per seed. Forecasts are checkpointed per origin, so an interrupted run resumes.

Both are machine-learning models trained by their authors on large corpora. They are not fitted to SG-24; at prediction time they learn from the history they are given.

## 2. Graph models

Training-period evidence shows the product graph's signal is same-day co-movement within sub-groups, not lead-lag:

- Same-sub-group pairs have a weekly sales correlation of 0.55, against 0.11 for random pairs.
- A sibling's past adds essentially no predictive value beyond a product's own past.

The graph models are built to use that co-movement, and each one comes with a **no-graph twin**: the same network, inputs, configuration, and seeds with the graph removed. The paired difference against the twin isolates the graph's effect, which the paper could not measure for GraphSAGE and GAT.

| Model | No-graph twin | Null controls (Level 3) |
|---|---|---|
| `hier_subgroup_gnn` | `hier_subgroup_gnn_nograph` (singleton sub-groups) | `random_groups` |
| `relational_stgnn` | `relational_stgnn_nograph` (empty graph) | `random`, `degree_preserving`, `permuted` |
| `chronos2_subgroup` | `chronos2_independent` (each product alone) | `random_groups` |
| `chronos2_neighbor_graph` | `chronos2_tabular` (no graph inputs) | `random`, `degree_preserving`, `permuted` |
| `tabpfn_static_graph` | `tabpfn_tabular` | none (as for the paper's static XGBoost) |
| `tabpfn_neighbor_graph` | `tabpfn_tabular` | `random`, `degree_preserving`, `permuted` |

- **`hier_subgroup_gnn`**: products send messages to sub-group nodes, and the sub-group state is passed back to its products.
  - The model forecasts each sub-group's total, then reconciles product forecasts toward that total with a learned weight.
  - An occurrence head, trained jointly, zeroes a product's forecast when it predicts no order with probability ≥ 0.5 (the MAE-optimal rule).
- **`relational_stgnn`**: a temporal convolution encodes each product's 4 x L operation history. It then applies one attention message-passing layer per relation (sub-group, group, plant, storage location), each with its own weights and a learned gate.
- **`chronos2_subgroup`**: Chronos-2's cross-learning attention is limited to sub-group siblings. `chronos2_all_products` (attention across all 40 products) shows whether restricting attention to the graph beats unrestricted pooling.
  - The grouping remaps Chronos-2's batch group ids.
  - On the first origin, the remap is checked to reproduce Chronos-2's own independent and cross-learning modes exactly.

**Foundation models with and without graph-derived inputs**, matched like the paper's XGBoost variants:

- **Chronos-2** (`train_chronos2_graph`).
  - `chronos2_tabular` uses the `chronos2` inputs and no graph information.
  - `chronos2_neighbor_graph` adds the paper's neighbor-graph block as past-only covariates: for each relation, the mean daily sales of the product's neighbours, observed up to `t - 1`. A unit test checks that these series equal the paper's `neighbor_*_sales_mean_lag1` features exactly.
  - Static graph descriptors are constant over time, so a pretrained sequence model cannot use them, and Chronos-2 has no static variant.
  - The cross-learning mode is chosen on validation for the tabular version and frozen for the graph version.
  - Level 1 is the MAE change when neighbour series are shuffled across products at the same origin.
  - Level-3 nulls rebuild the neighbour series from random, rewired, or relabelled graphs.
- **TabPFN** (`train_tabpfn_graph`).
  - TabPFN-v2, the backbone of TabPFN-TS, replaces XGBoost on the paper's exact feature stores: `tabpfn_tabular`, `tabpfn_static_graph`, and `tabpfn_neighbor_graph` use the same rows and the same columns as `xgb_tabular`, `xgb_static_graph`, and `xgb_neighbor_graph`.
  - It has no hyperparameters to tune here, so one fixed configuration is shared by all three variants. The point forecast is the predictive median.
  - Level 1 is the MAE change under within-origin permutation of the static and neighbor groups.
  - Level-3 nulls refit on the paper's own null feature stores (`run_structural_specificity_controls`).
  - Run through `calendar_audit`, the variants use the calendar-augmented groups.

Both GNNs share the same design choices:

- **Inputs** are the same as the paper's GraphSAGE/GAT (`train_pyg_gnn`): the tabular reference columns `columns_for(manifest, "xgb_tabular")`. These are own lags and shifted rolling summaries of the four operations, origin weekday and month, and metadata. There are no precomputed graph features, no target-date calendar, and no weekday history.
- **Preprocessing:** as in the paper, columns are standardized with training-row mean and standard deviation, and missing values become 0.
- **Output:** the raw sales forecast, trained with an L1 (MAE) loss and clipped at 0, as in the paper's GNNs.
- **Snapshots:** one per origin, so messages only mix products at the same origin.
- **Training:** full-batch Adam with at most 300 epochs, patience 40, and the best validation checkpoint restored.

The configuration is fixed in `new_models_config.json` before any evaluation. Each null draw is one fit; the default is 10 draws per family, against 30 x 3 seeds in the paper.

`evaluate_graph_models` reports:

- **Graph effect against the twin**, overall and for three product groups:
  - products with sub-group siblings (30 products, 96.5% of training volume)
  - products without siblings (10 products). This is a negative control, because the graph gives these products no sub-group neighbours.
  - intermittent products with siblings (8 products)
- **Level 3:** the paper's empirical rank `p = (1 + #{T_b <= T_real}) / (B + 1)` and median advantage against the null graphs.
- **Level 1:** learned gates or reconciliation weight, and the MAE change when the graph is removed at inference.
- **Level 2** against `xgb_tabular`, and the paper's error profile.

## 3. Calendar pipeline: calendar features fixed in every XGBoost variant

From now on, the calendar features are a fixed part of the XGBoost feature stores. They are added to the paper's existing feature groups:

| Added columns | Group |
|---|---|
| Target-date calendar: `cal_target_day_of_week`, `cal_target_month`, `cal_target_public_holiday`, `cal_target_eid_holiday`, `cal_target_days_from_eid` | `calendar` (next to the origin weekday and month) |
| Weekday-aligned history: `wd_sales_last`, `wd_sales_mean2`, `wd_sales_mean4`, `wd_sales_median4`, `wd_sales_ratio_recent` | `own_history` |

Every paper step reads its columns from the manifest's `feature_groups`. So the tabular, static-graph, neighbor-graph, control, and null-graph XGBoost models all receive the calendar features (feature parity), and Level 1 attributes them to the `calendar` and `own_history` groups. Rows, splits, metadata, and graph features are unchanged.

**`xgb_calendar` is the calendar pipeline's tabular XGBoost.** It is tuned with the paper's 48-point grid on the calendar feature store, and the lag window is selected on validation.

`experiments/run_calendar_audit_experiment.py` runs the paper's full framework on these feature stores:

| Framework part | Paper step |
|---|---|
| Feature stores, tuning, lag selection | `build_feature_store`, `tune_xgb_tabular`, `select_lag_windows` |
| Fixed-capacity models, seeds 0-2 | `train_persistence`, `train_xgb_tabular`, `train_xgb_static_graph`, `train_xgb_neighbor_graph` |
| Level 1: utilization | `explain_graph_features` (SHAP), `ablate_graph_features`, within-date perturbation |
| Level 2: utility | `paired_bootstrap`, date-block intervals, `run_fair_tuning_sensitivity` (equal budget, 24 trials) |
| Level 3: specificity | `run_structural_specificity_controls` (random, rewired, permuted; 30 draws by default) |
| Stability and sensitivity | `run_time_series_cv` (expanding-window folds), `run_sparsification_experiment` (graph density) |
| Error profile and summary | `build_disaggregated_error_tables`, `final_paper_analysis` |

Implementation notes:

- **No paper code is changed.** `focused_audit.calendar_audit <paper_module> [args]` runs any paper module with `make_features` replaced by the augmented version, so null graphs carry the calendar features too.
- **Separate folders.** Artifacts go to `data/focused_audit_calendar/` and reports to `results/calendar_audit/`. The pipeline refuses to write to the paper's `data/focused_audit/`.
- **Options:** `--core-only` runs only feature stores, tuning, lag selection, fixed-capacity fits, and Level 1. `--null-draws`, `--folds 0`, `--skip-equal-budget`, and `--skip-density` shorten a full run.

## 4. Chronos-2 v2 against `xgb_calendar`

`experiments/run_chronos2_calendar_experiment.py` builds the calendar pipeline core if it is missing, runs Chronos-2 v2 on the same rows, split, lag windows, and seeds as `xgb_calendar`, and evaluates it. All variants are pre-registered in [PREREGISTRATION_CHRONOS2.md](PREREGISTRATION_CHRONOS2.md) and `new_models_config.json` (`chronos2_calendar`), and all are reported.

- **Inputs:** sales history; past-only production, delivery, and factory issue; and the calendar features as known-future covariates (weekday name, public holiday, Eid holiday, days from Eid). History stops at `t - 1`.
- **Modes:**
  - `zs` is zero-shot.
  - `ft` is LoRA fine-tuned (r=8, alpha=16, learning rate 1e-5, 500 steps). It trains on each product's series up to the training end date, and keeps the checkpoint with the best validation loss (last 31 days up to the validation end date). The test period is never used. Each seed gets one fine-tune, shared by all groupings.
- **Attention groupings** at inference (model `chronos2_<mode>_<grouping>`):
  - `independent`: each product alone (the no-graph twin)
  - `all`: all 40 products
  - `group`: same product group (5 groups)
  - `subgroup`: same sub-group (19 groups)
- **Level 3:** random groupings with the same group sizes for `group` and `subgroup` (10 draws by default).
- **Evaluation** (`evaluate_chronos2_calendar`, reports in `results/calendar_audit/chronos2/`):
  - Primary comparison: per horizon, the variant with the lowest validation MAE against `xgb_calendar`. It "beats" `xgb_calendar` when the paired 95% date-block interval is below zero and the gain is at least 5%.
  - Every variant against `xgb_calendar`, with Holm-adjusted bootstrap p-values.
  - Graph effect of each grouping against its twin, by product stratum.
  - Level 3, and the paper's error profile.

## Availability contract

Everything follows the paper's rule that observed histories stop at `t - 1`, while known calendar fields and static memberships may be used at `t`.

- `tests/test_new_models.py` perturbs every value at or after the origin and checks that no input changes.
- The holiday calendar ([data/calendar/bangladesh_public_holidays_2023.csv](data/calendar/bangladesh_public_holidays_2023.csv)) is the government and bank public-holiday list published for 2023. It is not derived from sales.
- Eid dates follow the moon and are confirmed by government notice, usually days in advance, so they carry about ±1 day of uncertainty at long horizons.

## Smoke test (any laptop, about 3 minutes)

```bash
python -m pip install -r requirements-foundation.txt   # or requirements-chronos.txt for the calendar pipeline and Chronos-2 v2 only
python experiments/smoke_test_models.py               # add --skip-foundation to avoid model downloads
python -m unittest discover -s tests
```

The smoke test runs the real command-line entry points for the paper's tabular reference and every added model, including both GNNs, Chronos-2 and TabPFN with and without graph inputs, their twins, and one null draw per family. It also runs every step of the calendar pipeline (three XGBoost treatments, Level-1 SHAP and ablation, one expanding-window fold, equal-budget tuning, one Level-3 null draw, one graph density, the error profile, and the final analysis) and Chronos-2 v2 (all modes and groupings, a 2-step fine-tune, one null draw, and its evaluation against `xgb_calendar`). It uses a tiny slice: H=7, L=7, seed 0, two validation and two test origins, five GNN epochs, and a one-point tuning grid. It then builds the evaluation reports and checks the following:

- every model writes predictions in the paper's prediction-file contract
- those predictions cover exactly the `xgb_tabular` rows
- every value is finite and non-negative

Everything is written to a temporary folder through `FOCUSED_AUDIT_OUT`. Its error figures use four origins and are **not results**. The unit tests cover:

- leakage
- relation graphs against the paper's edge counts
- that null graphs keep sizes, edge counts, and degrees
- reconciliation coherence
- that the twin receives no messages
- that the same seed reproduces the same forecast
- that the calendar variant keeps the paper's rows and values, adds the new columns only to the `calendar` and `own_history` groups, and patches the null-control builders
- that Chronos-2 v2 fine-tuning data stops at the split dates and marks calendar covariates as known-future, that its groupings are partitions, and that the Holm correction is right

## Full runs (use a workstation or server)

```bash
python experiments/run_calendar_audit_experiment.py     # calendar pipeline, full framework -> results/calendar_audit/
python experiments/run_chronos2_calendar_experiment.py  # Chronos-2 v2 vs xgb_calendar -> results/calendar_audit/chronos2/
python experiments/run_new_models_experiment.py         # chronos2, tabpfn_ts in the paper pipeline -> results/new_models/
python experiments/run_graph_models_experiment.py       # graph models, twins, nulls -> results/graph_models/
```

The calendar pipeline's equal-budget step is 24 trials x 9 horizon-lag settings x 3 seeds per XGBoost variant, and its Level 3 is 30 draws per null family, as in the paper. Chronos-2 v2 fine-tuning is 3 LoRA runs of 500 steps; on CPU this takes much longer than on a GPU.

**macOS note:** PyTorch and XGBoost each ship their own OpenMP runtime. Training multithreaded XGBoost in a process that has already loaded PyTorch can crash (segmentation fault). Every step here runs in its own process. The paper's `run_fair_tuning_sensitivity` trains XGBoost and GraphSAGE/GAT in one process, so on macOS run those groups as separate invocations using `--models`.

Both scripts run the paper's fixed-capacity benchmark first if it is missing. Approximate cost on an Apple-silicon laptop, for three settings and three seeds:

- TabPFN-TS: about 10 s per origin, so about 20 minutes per seed for 112 origins
- Chronos-2: about 1 s per origin and mode
- relational GNN: about 45 s per fit, so about 70 minutes for 10 draws x 3 null families x 3 settings
- hierarchical GNN: seconds per fit
- TabPFN on the paper's feature stores: a few minutes per fit on Apple-silicon GPU (MPS) with about 3,800 training rows. That is 27 fits for 3 variants x 3 seeds x 3 settings, plus one per null draw, so use a CUDA GPU for full runs. The smoke test passes `--max-train-rows 400 --n-estimators 1`, options meant only for smoke tests.

Rerunning the paper's pipeline in a different environment can select different tabular settings from the published ones. Here, with Python 3.11 on macOS (pandas 2.3.3, scikit-learn 1.9.0, XGBoost 3.2.0), H=30 selected L=14 instead of L=7. The paper used the same XGBoost version on Windows with pandas 2.2.3 and scikit-learn 1.5.2. Comparisons are always paired within one run, so they stay valid; report the selected settings alongside the results.

## Licences and attribution

- Chronos-2 code and weights are Apache-2.0 (Amazon).
- TabPFN and TabPFN-TS code is Apache-2.0. The TabPFN-v2 weights are downloaded from Prior Labs at run time under their model licence and are not redistributed here. Built with TabPFN.
- TabPFN telemetry is switched off (`TABPFN_DISABLE_TELEMETRY=1`), and local mode sends no data to Prior Labs.
- Newer TabPFN weights (v2.5 and later) are gated behind a licence acceptance on Hugging Face. To use them, accept that licence yourself and set `tabpfn_ts.model_version`.
