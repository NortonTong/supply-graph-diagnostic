# Added models

This replica of [UNKN-Lab/supply-graph-diagnostic](https://github.com/UNKN-Lab/supply-graph-diagnostic) adds two forecasting models and a graph-model study for daily product-level sales orders on SG-24.

Everything is scored on exactly the same product-origin-target rows, chronological split, tabular-selected lag windows, and seeds as the paper's models. It is all evaluated with the paper's own paired date-block inference and error-profile code. The paper's code, data, and archived evidence are unchanged. The one exception is an optional output-folder override (`FOCUSED_AUDIT_OUT` in `src/focused_audit/common.py`); with the variable unset, the paper's location is used.

## 1. Forecasting models

| Model | What it is | Graph input |
|---|---|---|
| `calendar_ensemble` | Equal-weight average of `xgb_calendar` and `weekday_baseline` | none |
| `fm_calendar_ensemble` | Equal-weight average of `xgb_calendar`, `weekday_baseline`, `chronos2`, and `tabpfn_ts` | none |

Each ensemble member is also written as its own prediction set and audited the same way:

- **`xgb_calendar`** keeps every input of the matched `xgb_tabular` reference. It adds two groups of inputs:
  - known-future fields of the target date: weekday, month, public holiday, Eid holiday, and signed days from the nearest Eid holiday
  - weekday-aligned own-sales history: the last, mean-of-2, mean-of-4, and median-of-4 sales on the target's weekday, plus that mean relative to the recent 28-day level

  It reuses the tabular-selected XGBoost configuration and tree count (the paper's fixed-capacity contract), so any difference comes from the added inputs rather than extra tuning.
- **`weekday_baseline`** is the mean of the last four same-weekday, non-holiday sales observed by `t - 1`. Eid holiday targets are forecast as 0. Nothing is fitted.
- **`chronos2`** is [Chronos-2](https://arxiv.org/abs/2510.15821) (`amazon/chronos-2`), a pretrained transformer used zero-shot.
  - Inputs: sales history, the past-only production, delivery, and factory-issue series, and the known-future calendar.
  - Independent and cross-learning modes are chosen per horizon on validation MAE.
  - The point forecast is the 0.5 quantile. The model is deterministic, so seeds 0-2 replicate the same forecast.
- **`tabpfn_ts`** is [TabPFN-TS](https://arxiv.org/abs/2501.02945) with the TabPFN-v2 regressor (a pretrained transformer), run zero-shot and locally.
  - Inputs: sales history plus the known-future holiday covariates. TabPFN-TS cannot use past-only covariates.
  - It runs once per seed. Forecasts are checkpointed per origin, so an interrupted run resumes.

Both foundation models are machine-learning models trained by their authors on large corpora. They are not fitted to SG-24; at prediction time they learn from the history they are given. Ensemble weights are pre-registered: equal, and never tuned.

### Equal-budget tuning of `xgb_calendar`

`focused_audit.run_fair_tuning_calendar` also evaluates `xgb_calendar` under the paper's equal-budget contract (Table 5), not only the fixed-capacity contract:

- **Same search as the paper.** Each model and seed gets the first 24 points of the paper's 48-point grid, in the same order. Every trial uses 3,000 trees with early stopping after 75 rounds on validation MAE, for every horizon and lag window.
- **Independent selection.** Validation MAE then picks the configuration and the lag window separately for each model and seed, before any test evaluation.
- **Same comparison.** `xgb_calendar` is compared with equal-budget `xgb_tabular` using the paper's own best-by-horizon paired inference, with rows matched across lag windows.
- **The paper's own code.** Selection, summaries, and inference call `run_fair_tuning_sensitivity` and `paired_inference` directly. `xgb_tabular` runs are reused from the paper's fair-tuning folder when they exist with the same budget; otherwise they are trained with the paper's `train_xgb_best`.
- **Tested for equivalence.** A unit test checks that the trial loop reproduces `train_xgb_best` trial for trial on identical inputs.

Outputs are written as `calendar_fair_tuning_*.csv` and a report in the fair-tuning folder.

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

- **`hier_subgroup_gnn`**: products send messages to sub-group nodes, and the sub-group state is passed back to its products.
  - The model forecasts each sub-group's total, then reconciles product forecasts toward that total with a learned weight.
  - An occurrence head, trained jointly, zeroes a product's forecast when it predicts no order with probability ≥ 0.5 (the MAE-optimal rule).
- **`relational_stgnn`**: a temporal convolution encodes each product's 4 x L operation history. It then applies one attention message-passing layer per relation (sub-group, group, plant, storage location), each with its own weights and a learned gate.
- **`chronos2_subgroup`**: Chronos-2's cross-learning attention is limited to sub-group siblings. `chronos2_all_products` (attention across all 40 products) shows whether restricting attention to the graph beats unrestricted pooling.
  - The grouping remaps Chronos-2's batch group ids.
  - On the first origin, the remap is checked to reproduce Chronos-2's own independent and cross-learning modes exactly.

Both GNNs share the same design choices:

- **Inputs** are the `xgb_calendar` row.
- **Scaling:** operation-valued inputs are divided by the recent 28-day sales level, known at `t - 1`.
- **Output:** a scaled correction to `weekday_baseline`, trained with MAE in sales units.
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

## Availability contract

Everything follows the paper's rule that observed histories stop at `t - 1`, while known calendar fields and static memberships may be used at `t`.

- `tests/test_new_models.py` perturbs every value at or after the origin and checks that no input changes.
- The holiday calendar ([data/calendar/bangladesh_public_holidays_2023.csv](data/calendar/bangladesh_public_holidays_2023.csv)) is the government and bank public-holiday list published for 2023. It is not derived from sales.
- Eid dates follow the moon and are confirmed by government notice, usually days in advance, so they carry about ±1 day of uncertainty at long horizons.

## Smoke test (any laptop, about 1.5 minutes)

```bash
python -m pip install -r requirements-foundation.txt
python experiments/smoke_test_models.py               # add --skip-foundation to avoid model downloads
python -m unittest discover -s tests
```

The smoke test runs the real command-line entry points for the paper's tabular reference and every added model, including both GNNs with their twins and one null draw per family. It also runs equal-budget tuning of `xgb_calendar` against `xgb_tabular`. It uses a tiny slice: H=7, L=7, seed 0, two validation and two test origins, five GNN epochs, and two equal-budget trials per model. It then builds the evaluation reports and checks the following:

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
- that equal-budget tuning of `xgb_calendar` reproduces the paper's `train_xgb_best` exactly. This check runs in a fresh interpreter (see the macOS note below).

## Full runs (use a workstation or server)

```bash
python experiments/run_new_models_experiment.py     # calendar_ensemble, fm_calendar_ensemble -> results/new_models/
python experiments/run_new_models_experiment.py --equal-budget   # also equal-budget xgb_calendar vs xgb_tabular
python experiments/run_graph_models_experiment.py   # graph models, twins, nulls -> results/graph_models/
```

Equal-budget tuning over 9 horizon-lag settings and 3 seeds is 24 x 9 x 3 = 648 early-stopped XGBoost fits per model. `xgb_tabular` fits are skipped when the paper's equal-budget runs already exist with the same budget.

**macOS note:** PyTorch and XGBoost each ship their own OpenMP runtime. Training multithreaded XGBoost in a process that has already loaded PyTorch can crash (segmentation fault). Every step here runs in its own process. The paper's `run_fair_tuning_sensitivity` trains XGBoost and GraphSAGE/GAT in one process, so on macOS run those groups as separate invocations using `--models`.

Both scripts run the paper's fixed-capacity benchmark first if it is missing. Approximate cost on an Apple-silicon laptop, for three settings and three seeds:

- TabPFN-TS: about 10 s per origin, so about 20 minutes per seed for 112 origins
- Chronos-2: about 1 s per origin and mode
- relational GNN: about 45 s per fit, so about 70 minutes for 10 draws x 3 null families x 3 settings
- hierarchical GNN: seconds per fit

Rerunning the paper's pipeline in a different environment can select different tabular settings from the published ones. Here, with Python 3.11 on macOS (pandas 2.3.3, scikit-learn 1.9.0, XGBoost 3.2.0), H=30 selected L=14 instead of L=7. The paper used the same XGBoost version on Windows with pandas 2.2.3 and scikit-learn 1.5.2. Comparisons are always paired within one run, so they stay valid; report the selected settings alongside the results.

## Licences and attribution

- Chronos-2 code and weights are Apache-2.0 (Amazon).
- TabPFN and TabPFN-TS code is Apache-2.0. The TabPFN-v2 weights are downloaded from Prior Labs at run time under their model licence and are not redistributed here. Built with TabPFN.
- TabPFN telemetry is switched off (`TABPFN_DISABLE_TELEMETRY=1`), and local mode sends no data to Prior Labs.
- Newer TabPFN weights (v2.5 and later) are gated behind a licence acceptance on Hugging Face. To use them, accept that licence yourself and set `tabpfn_ts.model_version`.
