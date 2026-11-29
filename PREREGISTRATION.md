# Pre-registration: calendar study

This file fixes the models, search budgets, selection, hypotheses, and decision rules of the calendar study **before its full runs**. It is committed to git, so the commit date shows the plan came first. Any change after the first full run is listed under "Deviations" with its reason. It supersedes `PREREGISTRATION_CHRONOS2.md` (commit `0deb23a`), which was never run in full. The changes are:

- the reference `xgb_calendar` is tuned with the 24-trial equal budget instead of the 48-point grid;
- every lag window is run, and validation selects one per model, instead of using the tabular model's lag;
- the GNN family and the Chronos-2 `neighbor` grouping are added;
- H1 tests one validation-best model per family, instead of one Chronos-2 variant.

## Prior looks at the test data

**This study is not blind.** The plan is fixed before its runs, but the same 45 test dates had already been used in the ways below, and the paper itself reports results on them. Results should be described as pre-specified on a previously inspected test set, not as a fresh confirmation.

1. **The calendar inputs were chosen by test MAE.** A two-round pilot compared about 16 variants on the test set: the target calendar, weekday-aligned history, rolling refits, local scaling, a Tweedie loss, neighbour features, same-weekday averages with and without holiday handling, and ensembles. The target calendar and weekday history were kept because together they lowered test MAE (weekday history alone did not help at H=14). The information set is therefore test-informed, and the advantage of `xgb_calendar` over the paper's tabular XGBoost is not a finding of this study.
2. **Graph features on top of the calendar inputs were seen.** In the same pilot, adding all-relation neighbour features to the calendar XGBoost gave test MAE 302.4 / 313.3 / 347.9 at H = 7 / 14 / 30, against 306.8 / 309.9 / 361.2 without them. This is a look at the XGBoost part of H2.
3. **Simpler forecasts than the reference were seen to do better.** Full-test MAE at H = 7 / 14 / 30, from an earlier version of this replica:

   | Forecast | H=7 | H=14 | H=30 |
   |---|---|---|---|
   | `xgb_calendar` (earlier version: reused the non-calendar tuning) | 324.2 | 329.6 | 367.4 |
   | zero-shot Chronos-2 | 329.1 | 297.0 | 322.9 |
   | holiday-aware average of the last four same weekdays (no training) | 284.3 | 304.5 | 324.3 |
   | equal average of `xgb_calendar` and the row above | 283.2 | 291.3 | 326.2 |

   The last two are not part of this study. `xgb_calendar` is therefore **not** the most accurate non-graph forecast known on this test set, and beating it (H1) does not mean beating the simple same-weekday average.
4. **Zero-shot Chronos-2 was already compared with `xgb_calendar`.** Paired 95% intervals of delta MAE: [-55.7, 74.7], [-80.6, 24.6], and [-107.1, 25.9] at H = 7, 14, and 30. All include zero.
5. **The GNN output scale was motivated by test errors.** The paper's GAT and DCRNN have test bias of about -490 and -603 at H=7, close to an all-zero forecast.
6. **The dates in the sensitivity analysis** (2023-08-08 and 2023-08-09) were identified by inspecting the test period.
7. **Smoke tests** scored two test origins with shortened training. They were not used to choose anything.

Not seen on the full test set before this plan:

- the equal-budget calendar XGBoost family;
- the study's GNNs and their twins;
- fine-tuned Chronos-2, and Chronos-2 limited to groups, sub-groups, or neighbour covariates.

The analysis of which relations carry signal (sub-group co-movement) used training dates only.

## Data, rows, and split

- **Data:** SG-24, 40 products, 221 days. The target is the daily sales order in the source's unit (the unit itself is unverified).
- **Rows:** the paper's product-origin-target rows.
- **Split:** chronological 60/20/20 by target date: training up to 2023-05-12, validation up to 2023-06-25, test after.
- **Settings:** every horizon H ∈ {7, 14, 30} with every lag window L ∈ {7, 14, 30}. Seeds 0, 1, 2.
- **Availability:** observed histories stop at *t-1*. The target-date calendar (the published 2023 holiday list in `data/calendar/`) and static memberships may be used at *t*.

## Information available to each family

XGBoost and the GNNs read the same columns. **Chronos-2 does not have the same information**, so H1 compares whole forecasting approaches, not learners on equal inputs. H2 compares models within a family, where inputs match except for the graph.

| | XGBoost and GNN | Chronos-2 |
|---|---|---|
| Sales, production, delivery, factory issue | lags and rolling statistics over the last L ≤ 30 days | the full history up to *t-1* |
| Same-weekday history | 5 summary columns | only through the full series and the weekday covariate |
| Target-date calendar | weekday, month, public holiday, Eid, days from Eid | the same without month, for every past and future day |
| Product metadata (group, sub-group, plant, storage location) | yes | no (`group` and `subgroup` use memberships only to limit attention) |
| Neighbour information in the neighbor variant | neighbour means at lags 1, 7, 14, and 30 up to L, and static graph descriptors | the full neighbour series, without static descriptors |

## Families, variants, and twins (all reported)

| Family | Graph variants | No-graph twin | Search per (H, L, seed), selected on validation | Level-3 targets and nulls |
|---|---|---|---|---|
| XGBoost | `xgb_static_graph`, `xgb_neighbor_graph` | `xgb_tabular` (= `xgb_calendar`, the reference) | the paper's equal budget: the first 24 of 48 grid points (`max_depth` 3 and 5 only) | `xgb_neighbor_graph`: random, degree-preserving, permuted (the paper's null feature stores) |
| GNN | `graphsage`, `gat`, `rgcn` | `<arch>_nograph`: the same network on an empty graph | the paper's first 24 configurations: of 36 for GraphSAGE and R-GCN (hidden size 32 or 64), of 72 for GAT (hidden size 32 only); Adam, at most 300 epochs, patience 40 | each architecture: random, degree-preserving, permuted adjacency |
| Chronos-2 | `chronos2_<mode>_<grouping>` for groupings `all`, `group`, `subgroup`, `neighbor` | `chronos2_<mode>_independent` | `zs`: none (zero-shot). `ft`: two LoRA fine-tunes per seed, with and without neighbour covariates (r 8, alpha 16, learning rate 1e-5, 500 steps, best validation-loss checkpoint) | `group`, `subgroup`: random groupings with the same sizes. `neighbor`: random, degree-preserving, permuted |
| Baseline | | | | `persistence` |

Notes:

- **GNN inputs** are the tabular reference columns, z-scored on training rows with missing values set to 0, as in the paper's GNN sensitivity analysis. Graph models and twins both predict relative to the product's recent level (`forecast = s x output`, with `s` = the L-day mean of past sales + 1), because the paper's raw-scale GAT and DCRNN collapse towards zero forecasts.
- **R-GCN** uses the four relations as typed edges; GraphSAGE and GAT use their union.
- **Chronos-2 `neighbor`** adds the paper's neighbour block (mean daily sales of the product's neighbours per relation, up to *t-1*) as past-only covariates; its fine-tune includes them. `all` has no null, because one group of 40 has no alternative with the same group sizes.
- **Selection:** validation MAE selects the configuration per (H, L, seed) and then the lag per (H, seed), using the paper's `best_by_horizon`. The test set is never used for selection.

## Comparison rules

1. Same rows, split, and seeds for every family: 1,800 test rows per horizon (40 products x 45 dates), identical across lag windows. Information differs as described above.
2. Configurations, lags, and the validation-best model of a family are selected on validation only. Every run also stores its test forecasts, so test errors exist for unselected runs; they are never used for selection.
3. Every graph model is compared with a twin from its own family that differs only in the graph and has the same search.
4. The 24-trial budget is **per model**. Families differ in how many models validation chooses among, which is part of what H1 compares:

   | | Models considered for H1 | Configurations per (H, L, seed) |
   |---|---|---|
   | `xgb_calendar` (reference) | 1 | 24 |
   | GNN | 6 (3 architectures, graph and no graph) | 144 |
   | Chronos-2 | 10 (2 modes x 5 groupings) | no configuration search |

   For H2, validation chooses among 2 (XGBoost), 3 (GNN), and 8 (Chronos-2) graph models. Larger families are not penalised for this, so H1 is not conservative.
5. Level 3 uses 10 null draws per target. Draw *k* uses null seed 20261125 + *k* and the selected configuration and lag of seed *k* mod 3.
   - XGBoost and the GNNs are refitted on the null with model seed *k*; Chronos-2 `ft` `neighbor` is fine-tuned again on the null covariates; zero-shot Chronos-2 and the attention groupings are re-run at inference.
   - XGBoost uses the paper's null feature stores, where "permuted" shuffles neighbour columns within an origin. The GNNs and Chronos-2 `neighbor` share null adjacency matrices, where "permuted" relabels the products. The two are not the same null.
   - Null draws are made only after every planned lag and seed of the model is done, always from seeds 0-2. A draw whose source run is no longer the selected one is ignored.
6. Paired inference uses identical test rows, seed-averaged absolute errors, and the 7-date circular block bootstrap with 10,000 replicates.
7. Running the study in pieces gives the same models as running it at once: Chronos-2 fine-tuning and forecasts always cover the longest horizon, whichever horizons a command asks for.

## Confirmatory hypotheses

- **H1 (accuracy).** For each horizon, the validation-best model of each challenger family (GNN, Chronos-2, with or without a graph) has lower test MAE than `xgb_calendar`. 2 families x 3 horizons = **6 tests**.
- **H2 (graph utility, Level 2).** For each horizon and family (XGBoost, GNN, Chronos-2), the validation-best graph model has lower test MAE than its no-graph twin. 3 x 3 = **9 tests**.

"Validation-best" means the lowest validation MAE averaged over seeds at that horizon, each seed at its own selected lag and configuration.

## Decision rule

A test is **confirmed** when all of these hold:

1. the study is **complete**: every model of all three families has every planned lag and seed at every horizon, at the budget above, and the evaluation uses 10,000 replicates;
2. the 95% interval of paired delta MAE is entirely below zero;
3. the relative MAE gain is at least 5%;
4. the two-sided bootstrap p-value, 2 x min(P\*(delta < 0), P\*(delta >= 0)), survives the Holm correction at alpha = 0.05 within its hypothesis (6 tests for H1, 9 for H2).

Until the study is complete, every result is **provisional** and no test is confirmed. A later run can change which model validation selects for a family, and so which models a test compares; a correction for the number of tests does not protect against that. Partial reports compare only models whose planned runs at that horizon are all done.

## Limitations fixed in advance

- **Few independent dates.** The test period has 45 dates, about six 7-day blocks, so intervals and p-values are approximate.
- **Low power for H1.** The intervals seen for zero-shot Chronos-2 against `xgb_calendar` have half-widths of about 53 to 67 MAE (16-20% of the reference MAE). A true gain of 5-12% would probably not be confirmed, and a non-confirmed test is not evidence of no difference.
- **Level 3 cannot be significant.** With 10 draws the smallest attainable p is 1/11 ≈ 0.091. It also compares a three-seed mean for the observed graph with single-seed null refits, so null values are noisier; the paper averages its nulls over three seeds. Level 3 is descriptive.
- **The equal budget covers part of each grid** (see the families table), so it does not give any family's best attainable accuracy.

## Secondary and descriptive analyses (reported, not confirmatory)

- **Exploratory comparisons:** every model against `xgb_calendar`, and every graph model against its twin. Holm is applied within each table.
- **Graph effect by product stratum:**
  - all products;
  - products with sub-group siblings;
  - products without siblings, as a negative control where the graph effect should be about zero;
  - intermittent products with siblings (training zero rate of at least 0.5).

  Delta MAE and delta MASE are reported for each stratum.
- **Level 1 (usage):**
  - XGBoost: SHAP, ablation, and within-date perturbation (framework stage);
  - GNN: MAE increase when the graph, or one relation for R-GCN, is removed at inference;
  - Chronos-2 `neighbor`: neighbour series shuffled across products at the same origin.
- **Level 3 (specificity):**
  - Reported statistics: the empirical rank p = (1 + #{T_b <= T_real}) / (B + 1) and the median advantage A. Descriptive only.
  - Level-3 targets are fixed above per family, whichever graph model H2 selects.
- **Sensitivity:** H1 and H2 are recomputed without target dates 2023-08-08 and 2023-08-09, which look like a data cut-off.
- **Error profile:** the paper's Table-4 metrics for every selected model.
- **The paper's framework at fixed capacity on the calendar pipeline:** Levels 1-3, expanding-window folds, graph density, and error profile, written to `results/calendar_audit/`.

## Reporting

- Every variant, horizon, stratum, and null is reported, including negative and null results.
- A partial report is marked provisional, names the unfinished families, and confirms nothing.
- GNN and Chronos-2 runs record the git commit (`+dirty` marks uncommitted code); XGBoost runs use the paper's manifests, which record configuration and feature-store hashes but no commit.

## Deviations

None yet.
