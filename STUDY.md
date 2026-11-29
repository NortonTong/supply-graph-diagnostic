# Calendar study: every model family under the paper's framework

This replica of [UNKN-Lab/supply-graph-diagnostic](https://github.com/UNKN-Lab/supply-graph-diagnostic) extends the paper to three model families on daily product-level sales orders (SG-24). All of them use the same rows, split, and seeds, and are evaluated with the paper's own selection and inference code. The study is pre-specified but not blind: the test period had already been inspected, and the calendar inputs were chosen on it (see "Prior looks" in [PREREGISTRATION.md](PREREGISTRATION.md)).

The study asks two questions, pre-registered in [PREREGISTRATION.md](PREREGISTRATION.md):

- **H1 (accuracy):** does either challenger family (GNN, Chronos-2) beat `xgb_calendar`?
- **H2 (graph utility, Level 2):** in each family, does the best graph model beat its own no-graph twin?

Levels 1 and 3 of the paper's framework (usage, and specificity against null graphs) are reported for every graph model.

The paper's code, data, and archived evidence are unchanged. Every paper step runs through a wrapper, and the only edit is an optional output-folder override (`FOCUSED_AUDIT_OUT` in `src/focused_audit/common.py`); with the variable unset, the paper's folder is used.

## Models

**Information.** XGBoost and the GNNs read the paper's tabular inputs, plus:

- the **target-date calendar** in the `calendar` group: target weekday, month, public holiday, Eid holiday, and days from Eid;
- **weekday-aligned history** in the `own_history` group: the last, mean-of-2, mean-of-4, and median-of-4 same-weekday sales, and their ratio to the recent level.

Histories stop at *t-1*. The calendar is the published 2023 holiday list, so it is known in advance.

**Output (every model):** one point forecast of the sales order of product *i* on day *t+H*, for H = 7, 14, and 30. Every model is scored on the paper's rows and chronological split, with seeds 0-2.

| Family | No-graph twin | Graph variants | Tuning (selected on validation) |
|---|---|---|---|
| XGBoost | `xgb_tabular` = **`xgb_calendar`** (the reference) | `xgb_static_graph` (+ graph descriptors), `xgb_neighbor_graph` (+ neighbour-sales features) | the paper's equal budget: 24 trials (the first half of its 48-point grid) |
| GNN | `graphsage_nograph`, `gat_nograph`, `rgcn_nograph` (same network, empty graph) | `graphsage`, `gat`, `rgcn` (R-GCN: the four relations as typed edges) | the paper's first 24 GNN configurations (of 36; of 72 for GAT) |
| Chronos-2 | `chronos2_zs_independent`, `chronos2_ft_independent` (each product alone) | `_all`, `_group`, `_subgroup` (attention across those products), `_neighbor` (neighbour-sales series as covariates) | `zs`: zero-shot; `ft`: LoRA fine-tuned per seed, best validation-loss checkpoint |

Baseline: `persistence`.

- **Twins.** Each graph model's twin differs from it only in the graph, so the paired error difference is the graph's effect (Level 2).
- **GNN inputs** are the tabular reference columns, z-scored as in the paper's GNN sensitivity analysis. Graph models and twins both predict relative to the product's recent sales level, which stops the near-zero collapse of the paper's GAT and DCRNN.
- **Chronos-2** receives series instead of these columns. It sees the full history rather than at most 30 days, but no product metadata, so H1 compares approaches rather than learners on equal inputs:
  - sales history;
  - past-only production, delivery, and factory issue;
  - weekday, holiday, Eid, and days from Eid, known for every future day.

## Quick start (Windows and macOS)

The code avoids platform-specific calls, but it has only been run on macOS (Apple silicon, Python 3.11). Run the smoke test first on Windows.

Use Python 3.10-3.12, and run everything from the repository root.

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-study.txt
```

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-study.txt
```

Then, on either system, check the setup on a tiny slice:

```bash
python -m unittest discover -s tests
python experiments/run_study.py --smoke     # every stage end to end; ~2 minutes once the model weights are cached
```

Setup notes:

- **No environment variables are needed.** The runner sets the output folder and `PYTHONUTF8` itself.
- **Model downloads.** The first Chronos-2 run downloads `amazon/chronos-2` from Hugging Face. It is public, so no login is needed.
- **GPU.** On Windows, `pip install torch` gives a CPU build. For an NVIDIA GPU, install the CUDA build from pytorch.org first. Chronos-2 picks CUDA, then Apple MPS, then CPU automatically. The GNNs run on CPU by default for reproducibility; pass `--gnn-device cuda` to use a GPU.

## Running the study stage by stage

`experiments/run_study.py --stage <stage> [<stage> ...]` runs any subset of stages; `--stage all` is the default.

- **Resuming.** Completed runs are skipped, so an interrupted stage resumes where it stopped. `--force` recomputes.
- **Prerequisites.** Each stage needs the stages above it in the table below.

| Stage | Runs | Writes | Work in a full run |
|---|---|---|---|
| `data` | calendar feature stores (9 H x L settings), the tabular 48-point tuning, lag selection, fixed-capacity fits, SHAP | `data/focused_audit_calendar/` | 432 tuning fits, plus fixed-capacity fits |
| `framework` | the paper's framework at fixed capacity: Level 1 (SHAP, ablation, within-date perturbation), Level 3 nulls, expanding-window folds, graph density, error profile | `results/calendar_audit/` | about 1,300 tuning fits for the folds, 270 null fits, graph-density fits, SHAP, and bootstraps |
| `xgb` | XGBoost family under equal budget, plus Level-3 nulls | `data/focused_audit_calendar/study/` | 1,944 + 90 XGBoost fits |
| `gnn` | GraphSAGE, GAT, R-GCN and their twins, plus nulls | same | 3,888 + 270 GNN trainings; the longest stage |
| `chronos2` | Chronos-2 zero-shot and fine-tuned, every grouping, plus nulls | same | 6 + 30 LoRA fine-tunes; GPU recommended |
| `evaluate` | H1, H2, strata, Level 1, Level 3, sensitivity, error profile | `results/study/*.csv`, `status.json` | bootstraps only |
| `report` | report, LaTeX tables, forest plot | `results/study/STUDY_REPORT.md`, `tables/`, `figures/` | no fitting |

Filters split long stages into pieces:

- `--horizons 7 14` limits the `gnn` and `chronos2` stages and the null draws (the XGBoost fits always run every horizon);
- `--seeds 0` splits work by seed; a model is compared only once all three seeds are done;
- `--gnn-archs graphsage`, `--chronos-modes zs`, `--chronos-groupings independent neighbor`;
- `--skip-nulls`, to run the Level-3 nulls later. Null draws wait until every planned lag and seed of their model is done.

The order of the pieces does not change the results. Different `gnn` and `chronos2` pieces write different run files, so they can also run as separate processes, but do not run two `chronos2` pieces of the same mode at once: they share fine-tuned checkpoints. Use separate processes on macOS in any case, where PyTorch and XGBoost clash in one process.

### Report as you go

`evaluate` and `report` compare every model whose planned runs are done at a horizon. Only the `xgb` stage is required, because it provides the reference. Every report is **provisional** until the whole study is done.

```bash
python experiments/run_study.py --stage data xgb evaluate report      # first milestone: XGBoost family
python experiments/run_study.py --stage chronos2 evaluate report       # add Chronos-2, report again
python experiments/run_study.py --stage gnn --gnn-archs graphsage --horizons 7
python experiments/run_study.py --stage evaluate report --families xgboost gnn
python experiments/run_study.py --stage evaluate report --results-dir results/study_milestone2   # keep a snapshot
```

What a partial report contains:

- **Status.** `STUDY_REPORT.md` opens with FINAL or PROVISIONAL, the finished and planned runs per model, and the unfinished families. It then lists every run found, with its date and git commit (`+dirty` marks uncommitted code).
- **Provisional results.** Until every planned run is done, no test is called confirmed, and a comparison can still change: finishing a family can change which of its models validation selects. Differences and intervals are shown, but should be reported as provisional.

## Evaluation (paper's code, `focused_audit.evaluate_study`)

- **Selection.** The paper's `best_by_horizon` selects each model's configuration and lag per seed on validation.
- **Comparison.** `paired_inference_best_by_horizon` compares models on identical test rows: seed-averaged paired errors, with the 7-date circular block bootstrap (10,000 replicates).
- **Confirmed** means all of the following hold: the study is complete, the 95% interval is below zero, the gain is at least 5%, and the result survives the Holm correction.

| Output (`results/study/`) | Content |
|---|---|
| `h1_accuracy.csv` | H1: validation-best model of each challenger family against `xgb_calendar`, per horizon |
| `h2_graph_utility.csv` | H2: validation-best graph model of each family against its twin, per horizon |
| `graph_effect_strata.csv` | graph effect by product stratum: all, with sub-group siblings, without siblings (negative control), intermittent with siblings; delta MAE and delta MASE |
| `level1_usage.csv` | MAE increase when the graph is removed or permuted at inference |
| `level3_nulls.csv`, `level3_null_draws.csv` | observed graph against 10 null draws: empirical rank and median advantage (descriptive: the smallest attainable p is 1/11, and single-seed nulls are compared with a three-seed mean) |
| `completeness.csv` | planned and finished runs per model and horizon |
| `sensitivity_excluded_dates.csv` | H1 and H2 without 2023-08-08/09 (likely data cut-off) |
| `all_vs_xgb_calendar.csv`, `graph_vs_twin.csv` | exploratory: every model, Holm-adjusted |
| `error_profile.csv` | the paper's Table-4 metrics (micro/macro MAE, MASE, RMSSE, bias, tail errors, product win rate) |
| `validation_selection.csv`, `split_summary.csv` | which configuration and lag validation selected, and validation/test MAE per model |

## Availability contract and tests

Everything follows the paper's rule: observed histories stop at *t-1*, while known calendar fields and static memberships may be used at *t*.

`tests/test_study.py` checks the following (the GNN tests are skipped without PyTorch Geometric):

- **No leakage.** Perturbing every value at or after the origin (after the split end, for fine-tuning) changes no input.
- **Calendar pipeline.** It keeps the paper's rows and values, adds columns only to the `calendar` and `own_history` groups, and patches the null-control builders.
- **Graphs.**
  - The relation graphs match the paper's edge counts.
  - Null graphs keep sizes, edge counts, and degrees.
  - The Chronos-2 neighbour series equal the paper's neighbour features.
- **GNN twins.** A twin receives no messages, and the same seed reproduces training.
- **Statistics.** Holm, two-sided p-values, and the Level-3 empirical rank are computed correctly.
- **Partial studies.** A missing seed or lag, a shortened budget, or a partly run family keeps every result provisional; null draws wait for, and stay tied to, the selected runs; Chronos-2 results do not depend on which horizons one command asks for.

`--smoke` runs every stage on a tiny slice in a temporary folder: H=7, L=7, seed 0, two validation and two test origins, one trial, 3 GNN epochs, 2 fine-tuning steps, and one null draw. Its numbers are **not results**.

The holiday calendar ([data/calendar/bangladesh_public_holidays_2023.csv](data/calendar/bangladesh_public_holidays_2023.csv)) is the government and bank public-holiday list published for 2023; it is not derived from sales. Eid dates follow the moon and are confirmed by government notice, usually days in advance, so they carry about ±1 day of uncertainty at long horizons.

## Licences and attribution

- Chronos-2 code and weights are Apache-2.0 (Amazon).
- PyTorch Geometric is MIT-licensed.
