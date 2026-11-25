# Auditing Graph Signal in Supply-Chain Demand Forecasting

Public reproducibility package for:

> Thuan-Nguyen Tong, Le-Anh-Thuy Pham, and Hung-Nghiep Tran. **Auditing Graph Signal in Supply-Chain Demand Forecasting: A Three-Level Diagnostic Framework and Case Study on the SG-24 Dataset.** FDSE 2026.

Graph-aware forecasting can score better because it uses genuine relational information, but also because it receives extra covariates, is tuned more heavily, leaks future information, or smooths over a dense graph. This repository implements a three-level audit that asks:

1. **Utilization:** does the fitted model use graph-derived information?
2. **Incremental utility:** does that information lower error beyond a matched leakage-safe non-graph reference?
3. **Structural specificity:** is the gain specific to the observed graph rather than random, rewired, or permuted alternatives?

The framework is the main contribution. SG-24 is a scoped case study with 40 aligned products, 221 daily observations, and a dense metadata-projected graph.

## What is included

- `src/focused_audit/`: leakage-safe feature construction, XGBoost treatments, paired temporal inference, graph controls, graph-density sensitivity, and GraphSAGE/GAT training.
- `experiments/`: named entry points for the core audit and revision experiments.
- `data/raw/`: the SG-24 snapshot used by the paper.
- `focused_audit_config.json`: horizons, lags, seeds, split ratios, tuning spaces, bootstrap settings, and density settings.
- `paper/evidence/inputs/`: archived summary outputs and run manifests used by the final manuscript.
- `paper/reproduce_tables.py`: fast verification of the archived tables, GNN selection contract, and Level-3 statistics without retraining models.
- `paper/figures/`: final paper figures in PDF and GitHub-previewable PNG formats.
- `paper/RESULTS.md`: a compact map from paper claims to result files.

Large feature stores, predictions, checkpoints, and model binaries are intentionally excluded.

## Key SG-24 findings

| Evidence | Result | Interpretation |
|---|---|---|
| Level 1 | Neighbor features receive 6.32-7.23% of absolute SHAP attribution across horizons. | Graph-derived inputs are used. Usage alone does not establish utility. |
| Fixed-capacity Level 2 | The seven-day neighbor treatment improves mean MAE by 2.06%, but its paired interval crosses zero. | The mean gain is not robust under paired temporal uncertainty. |
| Equal-budget Level 2 | Retuned static graph features improve 14-day MAE by 3.08% with a pointwise interval of `[-19.41, -2.42]`. | Graph information is useful in this selected setting, not uniformly across horizons. |
| Density sensitivity | The full graph is best at seven days; sparse variants yield only small gains at 14 and 30 days. | No universally preferable sparse projection is established. |
| Architecture sensitivity | GraphSAGE improves the seven-day point estimate by 6.78%, then reverses direction at longer horizons; GAT is worse throughout. | Message passing can help in a selected setting, but the benefit is not persistent. |
| Level 3 | No observed effect separates consistently from all null families; none of nine unadjusted empirical tails is below 0.05. | Topology-specific value remains unestablished. |

These are dataset-specific findings. They should not be interpreted as a general ranking of graph and non-graph forecasting models.

## Paper figures

### Level 1: feature utilization

![Grouped SHAP utilization](paper/figures/revision3_usage_shap_split.png)

![Within-date perturbation](paper/figures/revision3_usage_perturbation_split.png)

### Level 3: structural specificity

![Observed graph against null controls](paper/figures/revision3_null_specificity_distribution.png)

## Quick verification of paper artifacts

This path does not retrain any model. It verifies the archived row counts, model-selection records, GNN contracts, null bundles, and reported metrics, then regenerates the table-row files and Level-3 figure.

```bash
python paper/reproduce_tables.py --figures
```

Expected final message:

```text
Verified: 54 GNN configurations x 24 trials; 18 selected GNN models; 9 null groups x 30 bundles x 3 seeds; paired rows and published metrics.
```

Generated files are written to `paper/tables/`, `paper/evidence/level3_statistics.csv`, and `paper/figures/`.

## Environment setup

Python 3.10 or newer is supported; the final experiments were run with Python 3.11.

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
```

On macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
```

For the XGBoost-only core audit, install `requirements-core.txt` instead. GraphSAGE and GAT require PyTorch and PyTorch Geometric from `requirements.txt`.

## Reproduce experiments from raw data

### Core three-level graph-feature audit

```bash
python experiments/run_all_final_paper_experiments.py --force
```

This regenerates entity reconciliation, feature stores, fixed-capacity XGBoost treatments, Level-1 usage diagnostics, paired date-block intervals, chronological fold checks, product/scaled metrics, and random/rewired/permuted controls.

### Final revision experiments

```bash
python experiments/run_revision_sensitivity_experiments.py --force
```

This uses the paper contract of three seeds, 24 trials per model-horizon-lag combination, 300 GNN epochs, patience 40, and densities 0.25, 0.50, 0.75, and 1.00. The runner includes the core prerequisites unless `--skip-core` is supplied.

A short code-path check is available:

```bash
python experiments/run_revision_sensitivity_experiments.py --smoke --force
```

The full run is computationally expensive because it includes XGBoost selection, GraphSAGE/GAT selection, 10,000-replicate paired inference, and graph-density experiments. The quick artifact-verification route above is the recommended first step.

## Reproducibility contract

- Target: `sales_order[i, t + H]` for `H in {7, 14, 30}`.
- Candidate lags: `L in {7, 14, 30}`.
- Splitting: chronological target-date 60/20/20 split.
- Availability: own and neighbor operational histories stop at `t - 1`; static metadata and known calendar fields may be available at `t`.
- Entity alignment: 41 temporal columns are reconciled to 40 metadata products; `POP001L12P.1` is excluded because it has no metadata/node mapping.
- Pairing: comparisons use identical product-date targets.
- Uncertainty: 10,000 circular moving-block replicates over target dates with block length seven; all 40 products remain together within a sampled date.
- Seeds: 0, 1, and 2.
- GNN supplement: GraphSAGE and GAT use the untyped binary union graph, 300 epochs, patience 40, and validation-selected configurations.

See [EXPERIMENT_MANIFEST.md](EXPERIMENT_MANIFEST.md) and [paper/RESULTS.md](paper/RESULTS.md) for the command-to-output map.

## Added models (replica extension)

This replica adds models scored on the paper's identical rows, split, lag selection, and seeds, and evaluated with the paper's paired date-block inference:

- **Calendar pipeline:** calendar features (target-date calendar in the `calendar` group, weekday-aligned history in `own_history`) are fixed in every XGBoost variant, and the paper's full framework is run on them with the paper's unchanged code. `xgb_calendar` is its tabular XGBoost.
- **Chronos-2 v2** against `xgb_calendar`: zero-shot and LoRA fine-tuned, with graph-defined attention groupings, no-graph twins, random-group nulls, and a pre-registered comparison ([PREREGISTRATION_CHRONOS2.md](PREREGISTRATION_CHRONOS2.md)).
- `chronos2` and `tabpfn_ts`: zero-shot, covariate-aware foundation models in the paper pipeline.
- Graph models, each with a matched no-graph twin and null-graph controls: a hierarchical product-sub-group GNN with reconciliation (`hier_subgroup_gnn`), a relation-typed spatio-temporal GNN (`relational_stgnn`), Chronos-2 with attention limited to sub-groups (`chronos2_subgroup`), and Chronos-2 and TabPFN with and without the paper's graph-derived features (`chronos2_tabular`/`chronos2_neighbor_graph`, `tabpfn_tabular`/`tabpfn_static_graph`/`tabpfn_neighbor_graph`).

```bash
python -m pip install -r requirements-chronos.txt      # calendar pipeline + Chronos-2 v2 (Windows and macOS)
python experiments/smoke_test_models.py --calendar-only # calendar pipeline + Chronos-2 v2 on a tiny slice
python experiments/run_calendar_audit_experiment.py     # full runs: use a workstation or server
python experiments/run_chronos2_calendar_experiment.py
```

See NEW_MODELS.md for the Windows and macOS quick start.

See [NEW_MODELS.md](NEW_MODELS.md) for definitions, the availability contract, evaluation outputs, compute notes, and licences. The paper's code, data, and archived evidence are unchanged apart from an optional `FOCUSED_AUDIT_OUT` output-folder override.

## How to cite

If you found our work useful, please cite us.

For the three-level graph-signal diagnostic framework and the SG-24 case-study results, please cite:

> Thuan-Nguyen Tong, Le-Anh-Thuy Pham, and Hung-Nghiep Tran. [Auditing Graph Signal in Supply-Chain Demand Forecasting: A Three-Level Diagnostic Framework and Case Study on the SG-24 Dataset](https://github.com/UNKN-Lab/supply-graph-diagnostic). FDSE, 2026. DOI: forthcoming.

```bibtex
@inproceedings{tong2026auditing,
  author    = {Thuan-Nguyen Tong and Le-Anh-Thuy Pham and Hung-Nghiep Tran},
  title     = {Auditing Graph Signal in Supply-Chain Demand Forecasting: A Three-Level Diagnostic Framework and Case Study on the SG-24 Dataset},
  booktitle = {Proceedings of FDSE 2026},
  year      = {2026},
  note      = {DOI forthcoming},
  url       = {https://github.com/UNKN-Lab/supply-graph-diagnostic}
}
```

If you use the SG-24/SupplyGraph dataset itself, please also cite the dataset paper:

> A. T. Wasi, M. S. Islam, and A. R. Akib. [SupplyGraph: A Benchmark Dataset for Supply Chain Planning Using Graph Neural Networks](https://arxiv.org/abs/2401.15299). 2024.

GitHub citation metadata are also provided in [`CITATION.cff`](CITATION.cff). Replace the forthcoming DOI and proceedings link after the publisher record becomes available.

## License

See [LICENSE](LICENSE) and [DATASET_LICENSE.txt](DATASET_LICENSE.txt). Users of the bundled SG-24 files should also follow the attribution requirements of the original SupplyGraph release.
