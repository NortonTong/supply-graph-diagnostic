# Progress report: added models for SG-24 demand forecasting

The goal is to improve the accuracy of daily product-level sales-order forecasts on SG-24, and to test graph-aware models fairly within the paper's three-level framework. All added models use the paper's exact forecasting rows, chronological 60/20/20 split, validation-selected lag windows, and seeds 0-2. They are compared with the paper's paired test-row error and date-block bootstrap.

## 1. Task, input, and output (shared by all models)

- **Output:** sales order of product *i* on target day *t+H*, for H = 7, 14, and 30 days. The forecast is a single number (an MAE-optimal point forecast); 1,800 test rows per horizon (40 products x 45 days).
- **Information available at forecast day *t*:**
  - observed operations up to *t-1*: sales order, production, delivery, factory issue
  - static product metadata: group, sub-group, plant, storage location
  - calendar fields
- **Metric:** MAE in units, as in the paper. MASE/RMSSE, bias, and tail errors are also reported by the evaluation scripts.

## 2. Baselines (from the paper)

| Model | Input |
|---|---|
| Persistence | yesterday's sales |
| Tabular XGBoost (main reference) | own lags and rolling stats of 4 operations, metadata, origin weekday/month |
| Static-graph XGBoost | tabular + graph descriptors (degree, PageRank, ...) |
| Neighbor-graph XGBoost | static + mean neighbour sales per relation (lags 1/7/14/30) |
| GraphSAGE / GAT | lag features on a 40-node graph per day (paper results; not re-run) |

## 3. Study design: three model families under the paper's framework

**Information.** For XGBoost and the GNNs, the paper's tabular inputs are extended with two feature groups:

- the target-day calendar (target weekday, month, public holiday, Eid holiday, days from Eid), added to the *calendar* group;
- same-weekday history (last, mean-of-2, mean-of-4, median-of-4, ratio to the recent level), added to the *own-history* group.

The paper's code is reused unchanged through a wrapper, so every XGBoost treatment and null-graph model receives these features, and Level 1 attributes them to those two groups. `xgb_calendar`, the tabular XGBoost on these features, is the reference. These inputs were chosen in a pilot scored on the test set, so the study is pre-specified but not blind ("Prior looks" in `PREREGISTRATION.md`).

**Three families.** In each family, every graph model has a **no-graph twin**: the same learner, inputs, search, and seeds, with the graph removed. The paired error difference against the twin is the graph's effect (Level 2).

| Family | No-graph twin | Graph variants | Search (validation only) |
|---|---|---|---|
| XGBoost | `xgb_calendar` | + static graph descriptors; + neighbour-sales features | first 24 of the paper's 48 grid points |
| GNN | the same network on an empty graph | GraphSAGE, GAT, R-GCN (relation-typed) on the paper's GNN inputs | first 24 of the paper's configurations (36; 72 for GAT) |
| Chronos-2 (pretrained time-series transformer) | each product alone | attention across all products, the product group, or the sub-group; neighbour sales as covariates | zero-shot, and LoRA fine-tuned on SG-24 training dates |

Model details:

- **GNN scale.** Graph models and twins predict relative to each product's recent sales level. This is meant to prevent the near-zero collapse of the paper's GAT and DCRNN (test bias -491 and -603 at H=7). The paper's GraphSAGE did not collapse: at H=7 it was the most accurate model of the paper's equal-budget comparison (350.3 against 375.7 for tabular XGBoost), but it was less accurate at H=14 (424.2 against 346.9) and H=30 (416.9 against 393.2).
- **Chronos-2** receives series instead: the full history rather than at most 30 days, but no product metadata. H1 therefore compares approaches, not learners on equal inputs. Its series are:
  - sales history;
  - the other three operations up to *t-1*;
  - the known future calendar.
- **Level 1 (usage):** the MAE change when the graph is removed or shuffled at inference.
- **Level 3 (specificity):** 10 null draws per target (neighbor-graph XGBoost, each GNN, and the Chronos-2 group, sub-group, and neighbour variants): random, degree-preserving, and permuted graphs, or random groupings with the same sizes.

**Pre-registered hypotheses** (`PREREGISTRATION.md`, fixed before the full runs):

- **H1:** per horizon, the validation-best model of the GNN and Chronos-2 families against `xgb_calendar` (6 tests).
- **H2:** per horizon, each family's validation-best graph model against its twin (9 tests).

A result is confirmed only when the whole study is complete, the paired 95% date-block interval is below zero, the gain is at least 5%, and the result survives the Holm correction. Product strata, a sensitivity analysis without the likely data cut-off dates (8-9 August), and the paper's error profile are also reported.

**Runs.** `experiments/run_study.py` runs one stage or family at a time, and the report is rebuilt after each stage, so results can be reported as they arrive. Until every planned run is done, reports are marked provisional and confirm nothing, because finishing a family can change which of its models validation selects.

## 4. Preliminary results (earlier versions; full test set, 3 seeds, test MAE)

H=30 uses L=14, selected on validation in our rerun; the paper selected L=7.

| Model | H=7 | H=14 | H=30 | Gain vs tabular (7/14/30) |
|---|---|---|---|---|
| Persistence | 716.1 | 663.6 | 665.8 | -90% / -85% / -73% |
| Tabular XGBoost (paper: 378.4 / 359.6 / 398.3 at L=7) | 377.4 | 358.6 | 384.8 | - |
| Static-graph XGBoost | 380.0 | 360.2 | 384.7 | -0.7% / -0.4% / 0.0% |
| Neighbor-graph XGBoost | 380.7 | 366.8 | 383.6 | -0.9% / -2.3% / +0.3% |
| `xgb_calendar` (earlier version: reused the non-calendar tuning) | 324.2 | 329.6 | 367.4 | +14.1% / +8.1% / +4.5% |
| `chronos2` (zero-shot) | 329.1 | **297.0** | **322.9** | +12.8% / **+17.2%** / **+16.1%** |

The tabular baseline reproduces the paper closely at H=7 and H=14. On the paper's original split, a pilot found that adding the target-day calendar and weekday history to tabular XGBoost lowered MAE by 11.2%, 5.8%, and 7.3% at H = 7, 14, and 30, with the paired 95% interval below zero at H=7.

These numbers come from earlier versions: `xgb_calendar` reused the tuning of the non-calendar tabular model, and `chronos2` was zero-shot, with cross-learning chosen on validation. Paired 95% intervals of delta MAE for zero-shot `chronos2`:

| Against | H=7 | H=14 | H=30 |
|---|---|---|---|
| Tabular XGBoost | [-105.7, 6.5] | [-117.5, -4.1] | [-108.3, -6.4] |
| `xgb_calendar` | [-55.7, 74.7] | [-80.6, 24.6] | [-107.1, 25.9] |

Zero-shot Chronos-2 is better than the paper's tabular XGBoost at H=14 and H=30, but not distinguishable from `xgb_calendar` at any horizon. The intervals of the other rows have not been computed. The table omits forecasts that are not part of the study; some of them scored better than `xgb_calendar` on this test set (listed under "Prior looks" in `PREREGISTRATION.md`).

All three families have passed end-to-end smoke tests on a tiny data slice. No full run of the study has been made.

## 5. Expected results and why

1. **Calendar-aware models should stay clearly ahead of the paper's models (about 5-15% lower MAE).**
   - SG-24 sales follow a strong weekly cycle: Friday is the Bangladesh weekend, with about 99% of product-days at zero.
   - There are multi-day closures at both Eids, and the test period contains Eid-ul-Azha.
   - The paper's features only include the *origin* weekday and no holidays, so they cannot anticipate these zero days.
2. **H1: a confirmed win over `xgb_calendar` is uncertain.**
   - Zero-shot Chronos-2 had 10-12% lower MAE at H=14 and H=30, but its intervals against `xgb_calendar` include zero. With 45 test dates, a gain of roughly 16-20% would be needed for the interval to exclude zero, before the Holm correction.
   - Fine-tuning on SG-24 training dates may add to the gain; this has not been tested on the full test set.
   - The GNNs read the same columns as `xgb_calendar`. The paper's GraphSAGE beat tabular XGBoost at H=7, so a GNN win there cannot be ruled out.
3. **H2: graph effects should be small and mixed for micro-MAE once calendar effects are modelled.**
   - In training data, products in the same **sub-group** co-move strongly (weekly correlation 0.55, against 0.11 for random pairs). But a neighbour's *past* sales add almost nothing beyond a product's own past.
   - The paper's graph is 88% dense, so most edges carry little information.
   - Part of what neighbour averages captured is the shared weekly and holiday pattern, which the calendar features now explain directly.
   - If a graph effect appears, it is most likely in models that pool same-day co-movement (sub-group attention in Chronos-2, message passing in the GNNs) and for products with siblings, not in lag-based neighbour features. Products without siblings are a negative control.
4. **Level 3 should separate graph structure from generic pooling.** If random groupings or rewired graphs help as much as the real graph, the benefit comes from pooling across products, not from the product relations. With 10 draws, Level 3 is descriptive: the smallest attainable empirical p is 1/11.

## 6. Next steps

1. Run the stages on a GPU server in this order, reporting after each: `data` and `xgb`, then `gnn`, `chronos2`, and finally `framework` (`python experiments/run_study.py --stage <stage> evaluate report`).
2. Report H1 and H2 with their intervals and corrections, then Levels 1 and 3, product strata, and the error profile.
3. List any deviation from the pre-registration with its reason.
