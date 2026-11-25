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

## 3. Added models

**A. Non-graph accuracy models**

| Model | Input added | Output |
|---|---|---|
| `weekday_baseline` | mean of the last 4 same-weekday sales (skipping holidays); 0 on Eid holidays | point forecast |
| `xgb_calendar` | tabular XGBoost + **target-day** weekday/month/holiday/Eid/days-from-Eid + same-weekday history | point forecast |
| `calendar_ensemble` | 50/50 average of the two rows above | point forecast |
| `chronos2` | Chronos-2 (pretrained transformer, zero-shot): sales history + other 3 operations + future calendar | median forecast |
| `tabpfn_ts` | TabPFN-TS (pretrained, zero-shot): sales history + future calendar | median forecast |
| `fm_calendar_ensemble` | equal average of `xgb_calendar`, `weekday_baseline`, `chronos2`, `tabpfn_ts` | point forecast |

`xgb_calendar` is evaluated under both of the paper's contracts: fixed capacity (reusing the tabular tuning) and equal budget (24 trials, validation-selected lag).

**B. Graph-aware models.** Each graph model is paired with a **no-graph twin** (same learner, inputs, configuration, and seeds, with the graph removed), so the paired error difference isolates the graph's contribution (Level 2). Each model also gets a usage diagnostic (Level 1) and null-graph controls (Level 3).

| Graph model | No-graph twin | Input | Graph use | Level 1 | Level-3 nulls |
|---|---|---|---|---|---|
| `hier_subgroup_gnn` | singleton sub-groups | paper GNN inputs* | product -> sub-group -> product messages; forecasts the sub-group total and reconciles products toward it; occurrence head for zero days | reconciliation weight; MAE change when graph removed | random sub-groups (same sizes) |
| `relational_stgnn` | empty graph | paper GNN inputs* | temporal encoder over the 4 x L lags; attention per relation (sub-group, group, plant, storage) with learned gates | relation gates; MAE change when graph removed | random, rewired, permuted |
| `chronos2_subgroup` | Chronos-2, each product alone | `chronos2` inputs | Chronos-2 attention limited to sub-group siblings (also compared with attention over all 40 products) | - | random sub-groups (same sizes) |
| `chronos2_neighbor_graph` | `chronos2_tabular` | `chronos2` inputs | adds the paper's neighbour block as covariates: mean daily sales of neighbours per relation, up to *t-1* | MAE change when neighbour series are shuffled across products | random, rewired, permuted |
| `tabpfn_static_graph` | `tabpfn_tabular` | paper tabular XGBoost columns | adds the paper's static graph descriptors (degree, PageRank, ...) | - | - |
| `tabpfn_neighbor_graph` | `tabpfn_tabular` | paper tabular XGBoost columns | adds static descriptors and the paper's neighbour-sales features | MAE change when static/neighbour columns are shuffled across products | random, rewired, permuted (the paper's own null feature stores) |

\*Paper GNN inputs, identical to the paper's GraphSAGE/GAT sensitivity models: own lags and rolling stats of the 4 operations, origin weekday/month, and metadata, z-scored on training rows with missing values set to 0. The output is raw sales trained with an MAE loss. No calendar, holiday, or weekday-history features are used, so the GNNs differ from the paper's GNNs only in how they use the graph.

The output of every graph model is the same point forecast of sales on day *t+H*. Chronos-2 is zero-shot: its cross-learning mode is chosen on validation for the twin and reused for the graph version. Static descriptors are constant over time, so Chronos-2 has no static-graph version. TabPFN is TabPFN-v2 (the backbone of TabPFN-TS) trained in context on the same rows and columns as the paper's three XGBoost variants, with one shared configuration and median forecasts.

**C. Calendar-augmented audit.** The paper's own audit is rerun with two groups of inputs added:

- the target-day calendar (target weekday, month, public holiday, Eid holiday, days from Eid), added to the *calendar* group
- same-weekday history (last, mean-of-2, mean-of-4, median-of-4, ratio to the recent level), added to the *own-history* group

The new inputs reach every XGBoost treatment (tabular, static, neighbor) and the null-graph models, so feature parity holds and Level 1 (SHAP) attributes them to those two groups. The paper's code is reused unchanged through a wrapper, with outputs in a separate folder. The TabPFN variants can be run on these augmented stores too.

## 4. Current results (full test set, 3 seeds, test MAE)

H=30 uses L=14, selected on validation in our rerun; the paper selected L=7.

| Model | H=7 | H=14 | H=30 | Gain vs tabular (7/14/30) |
|---|---|---|---|---|
| Persistence | 716.1 | 663.6 | 665.8 | -90% / -85% / -73% |
| Tabular XGBoost (paper: 378.4 / 359.6 / 398.3 at L=7) | 377.4 | 358.6 | 384.8 | - |
| Static-graph XGBoost | 380.0 | 360.2 | 384.7 | -0.7% / -0.4% / 0.0% |
| Neighbor-graph XGBoost | 380.7 | 366.8 | 383.6 | -0.9% / -2.3% / +0.3% |
| `weekday_baseline` | 284.3 | 304.5 | 324.3 | +24.7% / +15.1% / +15.7% |
| `xgb_calendar` | 324.2 | 329.6 | 367.4 | +14.1% / +8.1% / +4.5% |
| **`calendar_ensemble`** | **283.2** | **291.3** | 326.2 | **+25.0% / +18.8%** / +15.2% |
| `chronos2` (zero-shot) | 329.1 | 297.0 | **322.9** | +12.8% / +17.2% / **+16.1%** |

The tabular baseline reproduces the paper closely at H=7 and H=14. On the paper's original split, a pilot found paired 95% date-block intervals below zero at every horizon for the calendar-plus-weekday ensemble (gain of about 15-19% against a tabular replica). Paired 95% intervals for the table above have not been computed yet. The remaining models have so far only passed end-to-end smoke tests on a tiny data slice: TabPFN-TS, the foundation-model ensemble, both GNNs, the Chronos-2 and TabPFN graph variants with their twins and nulls, equal-budget tuning, and the calendar-augmented audit. Their full runs are planned on a GPU server.

## 5. Expected results and why

1. **Calendar-aware models should stay clearly ahead of the paper's models (about 15-25% lower MAE).**
   - SG-24 sales follow a strong weekly cycle: Friday is the Bangladesh weekend, with about 99% of product-days at zero.
   - There are multi-day closures at both Eids, and the test period contains Eid-ul-Azha.
   - The paper's features only include the *origin* weekday and no holidays, so they cannot anticipate these zero days. Even a simple same-weekday average beats every model in the paper.
2. **Foundation models should help most at longer horizons and as ensemble members.** Chronos-2 is already the best single model at H=30 without any training on SG-24. Pretrained models bring priors that 221 days of data cannot provide; GAT (trained from scratch) was 54-74% worse in the paper.
3. **Graph effects should stay small and mixed for micro-MAE, especially once calendar effects are modelled.**
   - Even without calendar features, graph XGBoost changes MAE by only -2.3% to +0.3% here.
   - In training data, products in the same **sub-group** co-move strongly (weekly correlation 0.55, against 0.11 for random pairs). But a neighbour's *past* sales add almost nothing beyond a product's own past.
   - The paper's graph is 88% dense, so most edges carry little information.
   - Graph benefit is therefore most likely to show for small and intermittent products (scale-free metrics, product strata) and in models that pool same-day co-movement (hierarchical sub-group GNN, sub-group-grouped Chronos-2), not in lag-based neighbour features.
4. **The GNNs should score close to the paper's GraphSAGE and below the calendar-aware models.** They now use the paper's GNN inputs, which carry no target-day calendar or holiday information. Their value lies in the graph effect against the no-graph twin, which is the framework's Level-2 estimand. The hierarchical sub-group GNN is the most likely to show one, because it pools same-day sub-group co-movement instead of relying on lagged neighbour values.
5. **The graph versions of Chronos-2 and TabPFN should behave like the graph XGBoost: small and mixed gains against their twins.**
   - Their graph inputs are the paper's lag-based neighbour features, which add little beyond own history.
   - If gains appear, the null controls show whether they depend on the observed graph or only on generic cross-product mixing.
   - Chronos-2's cross-learning across all products already helps, as validation selected it at every horizon. Comparing sub-group-only attention, all-product attention, and random groups separates graph structure from generic pooling.
6. **The calendar-augmented audit should lower the graph features' SHAP share and Level-2 gains.** Part of what dense-graph neighbour averages capture is the shared weekly and holiday pattern, which the calendar features now explain directly. If graph gains disappear while the no-graph twins and null graphs perform equally, that supports the paper's conclusion that the graph is used but has limited utility and specificity.

## 6. Next steps

- Run the full experiments on a GPU server: `run_new_models_experiment.py --equal-budget`, `run_graph_models_experiment.py`, and `run_calendar_audit_experiment.py`.
- Report paired date-block 95% intervals, Levels 1-3 for every graph model, and results by product stratum.
- Check robustness with expanding-window folds.
