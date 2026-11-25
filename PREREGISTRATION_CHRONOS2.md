# Pre-registration: Chronos-2 v2 against xgb_calendar

This file records every model variant, comparison, and decision rule **before** the full test evaluation. It is committed to git so the commit date shows the analysis plan came first. Any change after the full run must be listed under "Deviations" with its reason.

## Data and split

- **Data:** SG-24, 40 products, 221 days, sales-order target.
- **Rows and split:** identical product-origin-target rows and chronological 60/20/20 target-date split as the paper.
- **Settings:** horizons 7, 14, and 30, each with the lag window selected on validation by the calendar pipeline's tabular XGBoost.
- **Seeds:** 0, 1, 2.
- **Availability:** histories stop at *t-1*. Calendar fields come from the published 2023 Bangladesh holiday calendar (`data/calendar/bangladesh_public_holidays_2023.csv`).

## Comparator

`xgb_calendar` is the calendar pipeline's tabular XGBoost. It uses the paper's tabular inputs plus:

- the target-date calendar (in the `calendar` group)
- weekday-aligned history (in the `own_history` group)

It is tuned with the paper's 48-point grid and fixed-capacity contract (`experiments/run_calendar_audit_experiment.py`).

## Chronos-2 v2 variants (all reported)

| Mode | Groupings (attention at inference) |
|---|---|
| `zs` (zero-shot, `amazon/chronos-2`) | `independent`, `all`, `group`, `subgroup` |
| `ft` (LoRA r=8, alpha=16, learning rate 1e-5, 500 steps, batch 256) | `independent`, `all`, `group`, `subgroup` |

- **Inputs:** sales target; past-only production, delivery, and factory issue; known-future weekday name, public holiday, Eid holiday, and days from Eid.
- **Fine-tuning:** training data ends at the training end date. The checkpoint with the best validation loss is kept; validation covers the last 31 days up to the validation end date, evaluated every 100 steps.
- **Point forecast:** the 0.5 quantile.
- **Groupings:** `independent` is the no-graph twin. `group` and `subgroup` use the product metadata partitions. `all` lets all 40 products attend to each other.
- **Null controls:** 10 random groupings with the same group sizes, for each of `group` and `subgroup`, in each mode.

## Decision rules

1. **Primary comparison.** For each horizon, the variant with the lowest validation MAE (averaged over seeds) is compared with `xgb_calendar` on test.
   - **"Beats xgb_calendar":** the paired, seed-averaged 7-date circular block-bootstrap 95% interval of delta MAE is entirely below zero, and the relative MAE gain is at least 5%.
2. **Secondary comparisons.** Every variant is compared with `xgb_calendar`.
   - **Multiple comparisons:** two-sided bootstrap p-values are Holm-adjusted across all variants and horizons, at alpha 0.05.
   - **"Beats":** requires the rule above and Holm rejection.
3. **Graph effect.** Each of `all`, `group`, and `subgroup` is compared with the `independent` twin of the same mode.
   - **Strata:** all products, products with sub-group siblings, products without siblings (negative control), and intermittent products with siblings.
   - **Level 3:** empirical rank `p = (1 + #{T_b <= T_real}) / (B + 1)` and median advantage against the random groupings.
4. **Reporting.**
   - **Test set:** evaluated once.
   - **Completeness:** all variants, horizons, and strata are reported, including null and negative results.
   - **Error profile:** the paper's Table-4 metrics are reported for every variant and `xgb_calendar`.

## Deviations

None yet.
