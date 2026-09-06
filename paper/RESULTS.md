# Final Paper Results

This directory contains the small, public artifacts needed to trace the final manuscript's tables and figures. It does not contain trained models, prediction parquet files, or private working notes.

## Result map

| Paper item | Public source |
|---|---|
| Level-1 SHAP attribution | `evidence/inputs/main_results_summary.csv` and final figure `figures/revision3_usage_shap_split.pdf` |
| Level-1 perturbation | final figure `figures/revision3_usage_perturbation_split.pdf` |
| Fixed-capacity metrics | `evidence/inputs/main_results_summary.csv`, `disaggregated_error_summary.csv`, and `revision3_date_block_bootstrap_summary.csv` |
| Equal-budget XGBoost and GNN results | `evidence/inputs/fair_tuning_best_by_horizon_summary.csv` and `fair_tuning_best_by_horizon_paired.csv` |
| GNN tuning provenance | `evidence/inputs/fair_tuning_trials.csv`, `fair_tuning_best_by_horizon.csv`, and `gnn_manifests/` |
| Density sensitivity | `evidence/inputs/sparsification_summary.csv` and `sparsification_run_manifest.json` |
| Temporal folds | `evidence/inputs/revision3_split_stability_fold_level_summary.csv` |
| Level-3 null distributions | `evidence/inputs/null_seed_metrics.csv`, `null_draw_summary.csv`, and `null_distribution_summary.csv` |
| Formal Level-3 statistics | generated `evidence/level3_statistics.csv` |

## Compact result summary

| Setting | Candidate | MAE change versus matched tabular | Relative gain | Paired 95% interval |
|---|---:|---:|---:|---:|
| Fixed capacity, H=7, L=30 | Neighbor XGBoost | -7.79 | 2.06% | [-24.21, 5.98] |
| Equal budget, H=14, L=30 | Static-graph XGBoost | -10.69 | 3.08% | [-19.41, -2.42] |
| Equal budget, H=30, selected L | Static-graph XGBoost | -9.80 | 2.49% | [-31.56, 8.86] |
| GNN, H=7, L=30 | GraphSAGE | -25.47 | 6.78% | [-61.62, 7.92] |

Negative MAE change favors the graph-aware candidate. The H=14 static-graph interval is pointwise across several inspected horizons and variants. The GraphSAGE experiment is an architecture-sensitivity check, not a complete Level-3 GNN audit.

## Rebuild and verify

From the repository root:

```bash
python paper/reproduce_tables.py --figures
```

The script recomputes the Level-3 empirical values using `(k + 1) / (B + 1)`, verifies the archived GNN trial-selection contract, and regenerates the LaTeX table rows used to cross-check the manuscript.
