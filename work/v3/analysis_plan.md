# Pre-specified analysis plan (pipeline_v3, stages causal and models)

Written 2026-10-24, before any model in stages `causal` or `models` was run.
It covers the 2022-2024 development data. The full-history run uses the same plan unchanged;
only `SDUD_YEARS` changes. Any change after this date is recorded at the end of the file with a reason.

## Units and cohort
- Unit of observation: recall event x product. Unit of independence: FDA recall event (`event_id`).
- Primary cohort: `events_v3.csv` with baseline >= 100 prescriptions/quarter and `firm_exit == 0`
  (FDA-matched and text-parsed NDCs pooled). Matched-only and parsed-only are reported as sensitivities.
- All CIs: percentile bootstrap resampling whole recall events, 2000 draws, seed 0.

## B6. Recall effect: stacked event study with matched never-recalled controls
- Control pool: never-recalled, non-repackager products, active in the rebate snapshot of t-1 with no
  termination reported by t-1, labeler not exiting, baseline >= 50, complete windows, at every recall
  quarter t used by the treated cohort.
- Spec 1 (main): exact match on recall quarter t and rebate drug category (S/I/N); 5 nearest controls on
  log baseline volume, with replacement. Pre-trend is NOT matched, so it can be tested.
- Spec 2 (robustness): as spec 1, nearest on (log baseline, pre-trend), both standardised.
- Outcome: r_k = prescriptions in quarter t+k / baseline mean, k = -4..+2 (r capped at 3).
- ATT_k = mean over treated of (r_k - mean of its matched controls' r_k).
- Pre-trend test: difference in pre_trend (baseline slope / baseline mean), treated minus matched controls.
  A 95% CI excluding zero is reported as a failed parallel-trends check.

## B7. Excess depth
- excess_i = depth_i - mean depth of matched controls. Report mean and median at the recall-event level
  (one mean per event), with CI; and the excess share falling > 80%.

## B8. Targets
- (a) Severe loss: depth >= 0.8 or product absent from rebate snapshot at t+2. Metrics: ROC AUC, Brier score,
  calibration (5-bin expected calibration error, calibration slope).
- (b) Depth among non-severe events. Metric: MAE.
- (c) Depth, all events (continuity with the brief). Metric: MAE.
- (d) Recovery to 80% of baseline among products that fell below it: discrete-time hazard, AUC.

## B8. Baseline ladder (same for every target)
1. Mean / base rate. 2. FDA classification only. 3. Structured features (STRUCT). 4. Structured + text flags
(STRUCT + TEXT). 5. TF-IDF of reason_for_recall only.
Gradient boosting with median imputation fitted inside each training fold (no missing-value indicators).
Variables never used as features: `source`, `mol_src`, `firm_exit`, rebate exit, anything after t-1.

## B9. Evaluation and pre-specified tests
- Primary evaluation: 5-fold CV grouped by recall event, repeated 5 times with different group splits;
  metrics are the mean over repeats. Secondary: temporal holdout, train recall quarter <= 2023Q3, test later.
- **H1 (primary, the paper's claim):** text adds to structured features for depth.
  Statistic delta = MAE(rung 3) - MAE(rung 4), primary cohort, repeated grouped CV.
  Supported only if the 95% cluster-bootstrap CI excludes 0 AND the permutation p < 0.05
  (text block shuffled across recall events, 200 permutations).
- H2: same for severe loss, statistic Brier(rung 3) - Brier(rung 4).
- H3: structured beats FDA classification, MAE(rung 2) - MAE(rung 3), same rules.
- Results are reported whatever their direction. A CI containing 0 is reported as "no detectable gain at this
  sample size", with the number of recall events.

## C. Decision layer: newsvendor buffer for the recalled product
- Buyer exposed to the recalled product (sole-supplier contract for that NDC). Shortfall s = depth, in units of
  one quarter's baseline demand. Buffer q >= 0. Cost = cu * max(s - q, 0) + co * max(q - s, 0).
- Cost ratio cu/co is not in the data: reported for 1, 3, 9, 19 (critical ratio 0.50, 0.75, 0.90, 0.95).
- Policies, all out-of-fold under the primary CV: none (q = 0); unconditional quantile; FDA-class quantile
  (incumbent); structured quantile regression; structured + text quantile regression; oracle (q = s).
- Report: mean cost per event (co = 1), cost relative to the FDA-class policy with event-clustered CI,
  stockout rate P(s > q), mean buffer held.
- Limitations stated: single period, product-level exposure (molecule-level substitution out of scope), assumed
  cost ratio.

## Change log

### 2026-10-24, after the first 3-year development run, before the full-history run
The first run of stages causal and models on 2022-2024 is kept in the record (report_models_run1.md).
The changes below were motivated by those development results, which is stated here. The full-history run,
whose additional years (recalls 2014Q4-2022Q3 and 2024Q3-2025Q2) were never used in development, is the
confirmatory test of the plan including these changes. Nothing else changes.

C1. Recall Fragility Score (RFS), the named artefact.
- Definition: out-of-fold predicted probability of severe loss (target (a)) from an L2 logistic regression
  (C = 1.0, median imputation and standardisation fitted inside each training fold) on a fixed, small set of
  pre-recall structured features. No FDA class, no text:
  cat_S, cat_I, log_supp, own_share, hhi/10000, log_mol_rx, is_generic, log_pre, pre_cv, pre_trend,
  log1p(n_products_in_event), log1p(labeler_prior_events).
- Interpretation: standardised coefficients from a fit on all primary events, with 95% CIs from 1000
  bootstrap refits resampling recall events.
- H4: RFS beats the FDA classification for severe loss. Statistic Brier(FDA class only) - Brier(RFS),
  repeated grouped CV, cluster-bootstrap CI. Supported if the CI excludes 0. AUC, calibration slope and ECE
  are reported alongside.

C2. Calibrated decision layer.
- Quantile models in C are conformalised (one-sided split conformal): inside each training fold, recall events
  are split 75/25 into fitting and calibration sets; the quantile model is fitted on the first, the correction
  is the ceil((n+1) * CR)/n empirical quantile of (s - q_hat) on the second, and q = clip(q_hat + correction, 0, 1).
- Added policy: RFS-tercile quantile, q = training CR-quantile of depth within the event's RFS tercile
  (terciles cut on training-fold RFS). This is the direct comparison with the incumbent, which groups by FDA class.
- Uncalibrated quantile policies stay in the table for transparency.

C3. B6 spec 2 (pre-trend matched) is run for every cohort (matched-only, parsed-only), not only primary.

C4. Feature importance (descriptive, no test): drop-column importance for rung 3 under repeated grouped CV
(increase in depth MAE when each STRUCT feature is removed), plus the RFS coefficients of C1.

C5. Full-history configuration.
- `--years` selects SDUD years; the recall window is limited automatically to quarters where the rebate
  snapshot of t-1 and the SDUD baseline exist (rebate snapshots start 2014Q3).
- Temporal holdout (secondary) for any run: test = the last 12 recall quarters, train = earlier quarters.
  For the development run this is applied as before (train <= 2023Q3) because only 7 quarters exist.
- Permutation tests stay at 200 shuffles.

### 2026-10-24, after the full-history run (v3_full), before any further analysis
C6. Firm-grouped robustness check (motivated by a reviewer concern raised after the full run: text flags could
act as a proxy for the recalling firm). Same models and features as B8. Cross-validation grouped by the product's
labeler (all recalls of a labeler in the same fold), 5 folds, 5 repeats, on the primary cohort. Reported:
MAE(rung 3) - MAE(rung 4) for depth, Brier(rung 3) - Brier(rung 4) for severe loss, Brier(FDA class) - Brier(RFS),
each with a 95% CI resampling labelers. Interpretation fixed in advance: if the text gain keeps a CI above 0, the
text effect is not explained by firm identity; if the CI includes 0, H1/H2 are reported as possibly firm-confounded.
No permutation test (the pre-specified tests H1-H4 are unchanged).
