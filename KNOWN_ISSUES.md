# Known issues

- G3 timing budget is 10 minutes for the seed-42 demo. In a fresh Python 3.12 venv, the demo took 4.48 s and `paper-quality demo --timing` took 5.59 s including startup.
- The CLI hard-codes the `aggregation_method` description for the current citation aggregation rule.

## Author-level split leakage check is not executable

- spec §6 requires: "no author_id appears in more than one split"
- current schema: only `Paper.context.author_prior_publications` (a count),
  no stable author IDs
- consequence: the author-overlap check cannot be implemented; tests can only
  assert the check is a documented no-op
- fix in: Week 2, schema extension (same blocker as per-version text timestamps)
- until fixed: `check_no_leakage` must raise `NotImplementedError` (not silently
  pass) when author-level split checking is requested

## Cross-paper contribution leakage check is not executable

- spec §6 implies contributions should not cross splits, but the current
  schema lacks a cross-paper contribution identifier
- fix in: Week 2, schema extension
- until fixed: same NotImplementedError policy as above

## Evaluation path bypassed Assessor.assess and ignored model_available_on

- G4b found this through `test_evaluation_excludes_checkpoints_before_model_availability`.
- `evaluate()` called `model.predictor.predict()` directly, bypassing the model availability guard in `Assessor.assess()`.
- `_checkpoint_report()` now filters snapshots against `Assessor.available_on` before prediction. Both `evaluate()` and `backtest()` use this path.
- Pre-fix reports could contain scores for evidence cutoffs earlier than model availability. G5 will rerun the baseline before it is used as a comparison anchor.

## baseline_v0.1 findings (2026-12-07)

Source: reports/baseline_v0.1.json (synthetic data, TF-IDF + ridge, seed 42).

- Temporal drift dominates: cohort_macro_spearman at checkpoint 365 drops
  0.52 (2021) -> 0.33 (2022) -> 0.15 (2023). At checkpoint 0, 2023 spearman
  is -0.14 and pair accuracy is 0.48 (below chance).
- Overconfidence: interval_coverage is 0.55-0.70 vs 0.80 nominal, but
  abstention_rate is only 8%, and every abstention is due to
  short_or_missing_abstract. No uncertainty-based abstention fires.
- Checkpoint 365 is slightly better than checkpoint 0 (MAE 0.235 vs 0.258)
  but does not stop the drift.
- Implication for Phase 3: evaluate feature and model changes by whether they
  flatten the drift curve, not by mean NDCG. A change that improves the
  average but leaves 2023 near zero is not a real improvement.

## training_citation_mean eligibility filter (deferred from G4b)

- Location: evaluation/protocol.py, training_weights comprehension
- Current: training snapshots are not filtered by through >= available_on, so
  the baseline for change_from_training may include snapshots that serving
  would exclude
- Impact: diagnostic only; does not affect scoring or leakage protection
- Fix: apply the same eligible filter used in _checkpoint_report to
  training_weights; rerun baseline after fixing
