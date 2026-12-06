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
