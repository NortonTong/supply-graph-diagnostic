# Final-Paper Experiment Manifest

## Fast artifact verification

| Evidence | Archived inputs | Regeneration command | Generated artifact |
|---|---|---|---|
| Fixed-capacity metrics | `paper/evidence/inputs/main_results_summary.csv`, `disaggregated_error_summary.csv` | `python paper/reproduce_tables.py` | `paper/tables/extended_core_rows.tex`, `scaled_rows.tex` |
| Equal-budget XGBoost | `fair_tuning_best_by_horizon_summary.csv`, `fair_tuning_best_by_horizon_paired.csv` | same | `paper/tables/fair_xgb_rows.tex` |
| Density sensitivity | `sparsification_summary.csv` | same | `paper/tables/density_rows.tex` |
| Level-3 statistics | null draw, seed, and distribution CSVs | same | `paper/evidence/level3_statistics.csv`, `paper/tables/null_rows.tex` |
| GraphSAGE/GAT | fair-tuning trials, selected rows, and 54 run manifests | same | `paper/tables/gnn_rows.tex`, `gnn_configs_rows.tex` |
| Level-3 figure | null draw summaries | `python paper/reproduce_tables.py --figures` | `paper/figures/revision3_null_specificity_distribution.pdf` |

The verification script checks the published row counts, three-seed aggregation, 24-trial GNN grids, selected validation configurations, 30 null bundles per family and setting, and empirical Level-3 statistics.

## Full experiment entry points

| Final-paper evidence | Entry point | Main generated outputs |
|---|---|---|
| SG-24 data and graph summary | `experiments/run_data_and_graph_summary_experiment.py` | dataset and projected-graph summaries |
| Fixed-capacity benchmark | `experiments/run_selected_split_benchmark_experiment.py` | tabular/static/neighbor predictions and metrics |
| Level 1 utilization | `experiments/run_feature_utilization_experiment.py` | grouped SHAP and within-date perturbation summaries |
| Level 2 paired utility | `experiments/run_incremental_utility_experiment.py` | date-block bootstrap summaries |
| Temporal stability | `experiments/run_split_sensitivity_experiment.py` | expanding-window fold summaries |
| Level 3 specificity | `experiments/run_structural_specificity_experiment.py` | random/rewired/permuted distributions |
| Product/scaled diagnostics | `experiments/run_disaggregated_error_experiment.py` | product, MASE/RMSSE, bias, median, and tail metrics |
| Complete core audit | `experiments/run_all_final_paper_experiments.py` | all core outputs and figures |
| Equal-budget and GNN sensitivity | `focused_audit.run_fair_tuning_sensitivity` | trials, selections, paired comparisons, and manifests |
| Graph-density sensitivity | `focused_audit.run_sparsification_experiment` | density-specific graphs, predictions, and summaries |
| Final revision orchestration | `experiments/run_revision_sensitivity_experiments.py` | fair-tuning, GNN, density, and provenance outputs |
| Added models (replica extension) | `experiments/run_new_models_experiment.py` | zero-shot `chronos2`, `tabpfn_ts` in the paper pipeline, and `results/new_models/` paired inference and error profiles |
| Added graph models (replica extension) | `experiments/run_graph_models_experiment.py` | graph models, no-graph twins, null-graph draws, and `results/graph_models/` graph-effect, Level-1/2/3 audits |
| Calendar pipeline (replica extension) | `experiments/run_calendar_audit_experiment.py` | the paper's full framework (Levels 1-3, equal budget, folds, density, error profile) with calendar features fixed in every XGBoost variant; `xgb_calendar` = its tabular model; `results/calendar_audit/` |
| Chronos-2 v2 vs `xgb_calendar` (replica extension) | `experiments/run_chronos2_calendar_experiment.py` | zero-shot and LoRA fine-tuned Chronos-2 with graph groupings, twins, nulls, and the pre-registered comparison in `results/calendar_audit/chronos2/` |
| Smoke test of every added model | `experiments/smoke_test_models.py` | temporary end-to-end run on a tiny slice; no results |

## Frozen final contract

- Horizons: 7, 14, and 30 days.
- Candidate lag windows: 7, 14, and 30 days.
- Seeds: 0, 1, and 2.
- Equal tuning budget: 24 trials per model, horizon, lag, and seed.
- GraphSAGE/GAT: at most 300 epochs, patience 40, best validation checkpoint.
- Density requests: 0.25, 0.50, 0.75, and 1.00; the full projected graph has actual density 0.877.
- Paired inference: 10,000 circular date-block bootstrap replicates with block length seven.
- Level 3: 30 null bundles per family and horizon-lag setting, averaged over three seeds.
