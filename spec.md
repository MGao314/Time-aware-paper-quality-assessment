# Time-aware paper assessment

**Spec v0.1 (frozen 2026-12-06).** Interfaces and baseline defaults come from
commit `768d58f`. All nine review notes are resolved; deferred decisions are
listed under "Open decisions scheduled". Any change requires a dated Decision
block and a one-line rationale.

## Reading conventions

Sentences tagged `[SPEC: approved]` are hard requirements; Day-3 alignment must
match them. Sentences tagged `[SPEC: provisional]` are accepted for v0.1 but
will be revisited (target date given inline). Sentences tagged
`[SPEC: implementation detail]` describe current behavior and are **not** hard
requirements; they may change when the implementation changes.

## 1. System boundary

The system gives a reviewer a relative signal about a paper's potential impact, using the evidence available at a stated cutoff. The baseline estimates the percentile of a later outcome among papers in the same field and publication year. A score of `0.70` estimates the 70th percentile of that outcome. Claims of true scientific quality and automated publication decisions are outside the system boundary.

An assessment identifies the paper, reference cohort, requested date, evidence cutoff, checkpoint age and model availability date. A released score includes an uncertainty interval and its nominal coverage. An explicit `ABSTAIN` decision withholds the point score (`score = None`) and gives one or more reasons. An interval may accompany abstention when bounds are available. Both decisions return the available contribution breakdown. The current API represents abstention with `status="insufficient_evidence"`.

**Decision (v0.1, 2026-12-06):** The public JSON encoding is
`status="insufficient_evidence"`. The literal string `"ABSTAIN"` is not used in
the payload. Rationale: `insufficient_evidence` is self-describing to
downstream consumers and preserves the existing JSON contract without a
compatibility shim. "ABSTAIN" remains the design-level name for the decision
and is used in prose and tests, not in the serialized contract.

The prototype accepts a seeded synthetic dataset or dated records supplied as JSON. The synthetic outcome is a noisy rubric measured at a configured horizon. A real-data study must identify its endpoint and reference population so a reviewer can interpret the percentile.

**Decision (v0.1, 2026-12-06):**
- **Approved as v0.1 default:** field-year comparison cohorts and a 730-day
  outcome horizon, as already stated in the reference configuration.
- **Hard requirement (not deferred):** any citation-derived endpoint must
  exclude citations with `observed_on <= evidence_through` at the prediction
  checkpoint. This is a leakage condition and is enforced by the leakage
  check, not left to the data study.
- **Deferred to Week 2 (before real-data integration):** the choice between a
  peer-review-derived outcome and a citation-derived outcome, and the exact
  measurement window for that choice. Target decision date: Week 2.

## 2. Module interfaces

Names in the signatures are relative to `paper_quality`. `date` is a calendar date, `np.ndarray` is a NumPy array and `csr_matrix` is a SciPy sparse matrix. Input records are defined in the [data schema](paper_quality/data/schema.py).

### Data

```text
data.io.load_dataset(path: str | Path) -> Dataset
data.io.save_dataset(dataset: Dataset, path: str | Path) -> None
data.synthetic.generate_dataset(seed: int = 42, first_year: int = 2009,
    last_year: int = 2023, papers_per_field_year: int = 36, horizon_days: int = 730) -> Dataset
```

`Dataset` contains papers, citations and outcomes. A paper can be scored without its own outcome. Paper IDs must be unique, and a supplied contribution ID must resolve on the cited paper. Publication context must be dated by publication. A citation cannot precede the cited paper or a known citing paper. These validity rules apply to JSON and direct Python scoring. The audit found that the direct path currently bypasses the dataset's citation checks.

### Features

```text
features.snapshots.index_citations(dataset: Dataset) -> dict[str, list[Citation]]
features.snapshots.make_snapshot(paper: Paper, citations: Sequence[Citation], age_days: int,
    citation_weights: dict[str, float]) -> Snapshot
features.encoder.FeatureEncoder.fit_transform(self, snapshots: Sequence[Snapshot]) -> csr_matrix
features.encoder.FeatureEncoder.transform(self, snapshots: Sequence[Snapshot]) -> csr_matrix
```

Build each snapshot at `Paper.published_on + age_days` using the whitelist in section 3. Fit the text vocabulary, inverse document frequencies and structured encoder on training snapshots only. Use those fitted transforms for calibration, test and serving.

### Citation quality

```text
citation_quality.classifier.classify_context(context: str) -> str
citation_quality.weighting.citation_evidence(citations: Iterable[Citation], through: date,
    weights: dict[str, float]) -> CitationEvidence
```

For one cited paper, apply an eligible function annotation or classify the visible context as `background`, `method`, `result`, `deep_use`, `review_mention` or `unknown`. Return the selected records, counts by function and total configured weight. The baseline keeps the strongest visible context per citing paper and assigns unknown contexts zero weight by default. [Reference weights](configs/default.toml)

**Decision (v0.1, 2026-12-06):** The reference weights in
`configs/default.toml` are approved for v0.1. The single-context rule is
**provisional**: it is retained for auditability but is known to under-count
cases where one citing paper genuinely uses two contributions of the cited
paper. [SPEC: provisional, revisit Week 2] v0.2 will retain all visible
contexts and attribute each to its contribution, with `unattributed_weight`
reserved for contexts that cannot be attributed. Target decision date for the
v0.2 rule: Week 2 (before citation-quality upgrade).

### Models

```text
models.assessor.fit_assessor(dataset: Dataset, config: Config) -> Assessor
models.assessor.Assessor.assess(self, paper: Paper, citations: Sequence[Citation],
    as_of: date) -> Assessment
models.assessor.CheckpointModel.uncertainty_for(self, snapshot: Snapshot, predicted: float)
    -> tuple[tuple[float, float] | None, tuple[str, ...]]
models.early.EarlyPredictor.fit(self, features: csr_matrix, targets: np.ndarray,
    weights: np.ndarray) -> None
models.early.EarlyPredictor.predict(self, features: csr_matrix) -> np.ndarray
models.pairwise.sample_pairs(targets: np.ndarray, cap: int, rng: np.random.Generator) -> Pairs
models.pairwise.PairwiseRanker.fit(self, features: csr_matrix, cohorts: tuple[Cohort, ...],
    row_weights: np.ndarray, cap: int, seed: int) -> None
models.pairwise.PairwiseRanker.margins(self, features: csr_matrix) -> np.ndarray
models.pairwise.PairwiseRanker.preference_probability(left: np.ndarray,
    right: np.ndarray) -> np.ndarray
```

The baseline trains a percentile predictor and a pairwise ranker at each configured checkpoint. The predictor uses within-cohort outcome midranks scaled to `[0, 1]`. The ranker compares two papers in the same cohort and skips tied outcomes. The assessor returns the latest completed checkpoint. It forms an interval around the predicted percentile using absolute errors on the calibration split, clipping the bounds to `[0, 1]`. If evidence or calibration support fails a configured threshold, or the interval exceeds the width limit, return `ABSTAIN`.

For a prediction presented as available at its evidence cutoff, require `model_available_on <= evidence_through <= requested_as_of`. Model availability includes calibration. The audit found that the current scorer checks the requested date but can select a checkpoint that predates its model.

**Decision (v0.1, 2026-12-06):** v0.1 supports **prospective assessments
only**. A request is rejected when `model_available_on > evidence_through`.
Explicitly labeled retrospective assessment with a later model is **not
supported** in v0.1. Rationale: retrospective use weakens the leakage
guarantee and complicates the temporal evaluation protocol; it can be
reintroduced later as a separate, clearly labeled mode.

### Aggregation

```text
aggregation.contributions.summarize_contributions(paper: Paper,
    evidence: CitationEvidence) -> ContributionSummary
```

Return one row per represented contribution, including those with zero attributed weight. Report `id`, `kind`, `source` and `weighted_citations`. The baseline labels abstract-inferred cues with `source="abstract"` and a null ID. The sum of the rows' weights plus `unattributed_weight` must equal the total selected citation weight, within floating-point precision.

Report the maximum row weight and the arithmetic mean across all rows, including zeros. Both are zero for an empty breakdown. The ridge predictor uses `log1p` of these two values and of the unattributed weight alongside the contribution counts, text and other features. The assessment reports the weights in their original units.

**Decision (v0.1, 2026-12-06):** v0.1 does **not** provide a per-contribution
estimate of how much each contribution changed the final model score. The
per-contribution weight and `unattributed_weight` already provide the
auditability required by Section 5. A score-change estimate is a deferred
explainability enhancement, not a v0.1 requirement. Target decision date:
after real-data integration, not before.

### Evaluation

```text
temporal.splits.fitting_cohorts(dataset: Dataset, protocol: ProtocolConfig)
    -> tuple[CohortSelection, CohortSelection]
temporal.splits.held_out_cohorts(dataset: Dataset, protocol: ProtocolConfig) -> CohortSelection
evaluation.metrics.summarize_metrics(groups: list[EvaluationRows]) -> dict
evaluation.protocol.evaluate(dataset: Dataset, config: Config) -> dict
evaluation.protocol.backtest(dataset: Dataset, configs: list[Config]) -> dict
```

Training publication years must strictly precede test publication years. With the baseline's separate calibration split, require `max(train_years) < min(calibration_years)` and `max(calibration_years) < min(test_years)`. All feature checkpoints must precede the outcome horizon. In every split, a label must reach its horizon and be observed strictly before that split's cutoff. Training closes at the start of calibration, calibration closes at the start of testing, and test labels close at `evaluation_as_of`. The baseline records and excludes undersized or incompletely labeled field-year cohorts.

Report percentile error, within-cohort ranking performance, interval coverage and width, and abstention rate by test year and checkpoint. Include performance on released scores and change from the first test year. The baseline weights recent training cohorts more heavily and freezes each fitted model across its test years. A backtest refits each model vintage with its own cutoffs. The audited synthetic run yielded 55.4% coverage for the 2023 publication checkpoint at 80% nominal coverage.

**Decision (v0.1, 2026-12-06):** v0.1 does **not** set a hard coverage-loss
threshold. It sets a reporting rule instead: every evaluation report must state
the nominal coverage and the observed coverage per test year and checkpoint.
When observed coverage falls more than 10 percentage points below nominal for
any test year, the report must carry an `UNDERCOVERAGE_WARNING` for that
year/checkpoint. The formal threshold that triggers recalibration or score
withholding is deferred. Target decision date: Week 3 (after the first
real-data backtest).

## 3. Early-feature whitelist

The publication snapshot may use only the fields below, in the versions available by its cutoff. The names are paths on the input records. Optional fields may be missing.

| Allowed publication fields | Permitted use |
| --- | --- |
| `Paper.title`, `Paper.abstract` | Publication-version text and abstract length. |
| `Paper.field` | Field feature and membership in the reference cohort. |
| `Paper.context.author_prior_publications`, `Paper.context.venue_prior_field_share` | Historical context computed only from records available by `Paper.context.as_of`, which must be on or before `Paper.published_on`. |
| `Paper.contributions[].kind`, `Paper.contributions[].description` | Publication-time contribution type, text and counts. Fallback cues may be derived from the eligible abstract. |
| `Paper.id`, `Paper.contributions[].id`, `Paper.published_on`, `Paper.context.as_of` | Identification, attribution, cohort year and date checks. Identifiers are join keys. |

The baseline derives TF-IDF features from eligible text and uses the structured keys `field`, `abstract_length`, `prior_publications`, `prior_publications_missing`, `venue_field_share`, `venue_field_share_missing`, `contribution_count` and `contribution:<kind>`. The allowed kinds are `conceptual`, `proof`, `method`, `empirical`, `resource` and `other`.

**Decision (v0.1, 2026-12-06):** The publication checkpoint uses the
publication record alone, with **zero citation evidence**. The evidence cutoff
is `Paper.published_on` (inclusive) for publication-record fields, but any
citation with `observed_on >= published_on` is **excluded**, because same-day
availability cannot be reliably established from the record. The current
implementation behavior of admitting same-day citations is a
`SPEC_VIOLATION` and must be changed to match this decision. Citation-update
checkpoints use the configured ages (180 and 365 days) with
`evidence_through = published_on + age_days`.

At a **citation update**, the additional allowed fields are `Citation.paper_id`, `Citation.citing_paper_id`, `Citation.observed_on`, `Citation.context`, `Citation.function` and `Citation.contribution_id`. IDs link and deduplicate records. The observation date must cover availability of the context and any supplied annotation or attribution, and must fall between publication and the update cutoff, inclusive. The update may derive `weighted_citations`, `citation:<function>`, `max_attributed_weight`, `mean_attributed_weight` and `unattributed_weight`. The reference update ages are 180 and 365 days.

**Decision (v0.1, 2026-12-06):** v0.1 runs on seeded synthetic data and does
not resolve real-input availability. The following is recorded as a **known
gap and a blocking condition for real-data integration**: every field admitted
by the whitelist must carry verifiable availability evidence (a timestamp or a
version reference). The current paper schema has no per-version text
timestamp, so revised abstracts, author history, contribution descriptions and
later citation annotations cannot yet be admitted to an early snapshot. A
schema extension (e.g., an `as_of` field or a version table) is required before
real data is used. Target decision date: Week 2 (before real-data integration).

## 4. Key design decisions

| Decision | Rationale |
| --- | --- |
| Use a relative signal for human review. | A paper's standing depends on the chosen endpoint, field and period. |
| Return uncertainty and allow `ABSTAIN`. | A reviewer needs to know when sparse evidence or weak calibration prevents a defensible score. |
| Support function-weighted citations and pairwise preferences. | Citation function distinguishes kinds of use, and within-cohort pairs express which paper ranked higher on the declared endpoint. |
| Evaluate on strictly later publication years and report results by year. | Later cohorts reveal changes in predictive relationships and interval coverage. |
| Freeze each early feature at its availability cutoff. | A historical prediction is interpretable only with information available when it could have been issued. |
| Expose the per-contribution breakdown and aggregation rule. | Reviewers can trace which contributions received credit and how much evidence lacks an attribution. |

## 5. Prohibited behaviors

- Presenting a signal as a verdict on scientific quality, or forcing a numeric score after an `ABSTAIN` decision.
- Using raw citation counts as the only target, including by ranking papers solely by raw count, or substituting a journal impact factor for a paper-level outcome.
- Feeding `Outcome.value`, `Outcome.observed_on`, future citations, later text revisions, or author or venue statistics that incorporate later records into an early prediction. Outcomes belong to fitting, calibration and evaluation according to their split.
- Reporting a random paper split as temporal evaluation, allowing overlapping train and test years, or fitting preprocessing, model parameters or calibration on held-out test data.
- Reporting only a pooled paper score while hiding the contribution rows or silently dropping selected citation weight.
- Adding dependencies without explicit approval.
- **Dependency allowlist (v0.1, 2026-12-06):** `numpy`, `scipy`, `scikit-learn`, plus `streamlit`
  (thin serving layer only, added with Section 2.7). Any addition requires a
  spec update with a one-line rationale and a license note.

## 6. Week-1 acceptance checklist

- [ ] **Synthetic end-to-end run.** From the repository root, `python -m paper_quality demo --config configs/default.toml` completes on the seeded fixture and reports dated training, calibration and test cohorts, percentile and pairwise metrics, coverage and abstention at each checkpoint. Assess the same held-out paper at publication and after an update and inspect the cutoff and contribution rows in both results. [Scoring example](README.md#run-the-prototype)
- [ ] **Contract tests.** `python -m unittest discover -s tests -v` passes with all existing tests preserved. Assert JSON round-trip, a relative score within its interval in `[0, 1]`, an explicit abstention with a null score and reasons, the preference label for a pair with known outcomes, and reconciliation of contribution weights. Verify that the loader and direct scorer both reject pre-publication citations and unknown contribution IDs.
- [ ] **Leakage check.** Verify that adding a later citation or annotation leaves the earlier snapshot and assessment identical for a fixed model. With split membership fixed, changing held-out inputs or labels must leave the fitted encoder, models and calibration unchanged. Exercise overlap or reversal of split years, labels at the exclusive cutoff, and a model vintage later than the requested evidence checkpoint. Verify day-0 handling against the reviewed cutoff in section 3.
- [ ] **No missing modules.** Import and exercise the six interfaces in section 2 on the synthetic fixture, including the temporal split helpers and CLI used by the end-to-end run. Each required operation must return the specified result or documented validation error. A placeholder implementation fails this check.

## Open decisions scheduled

- Week 2: real-data outcome choice and measurement window (Section 1).
- Week 2: schema extension for per-field availability evidence (Section 3).
- Week 2: multi-context citation attribution rule, v0.2 (Section 2.3).
- Week 3: formal coverage-loss threshold for recalibration / withholding
  (Section 2.6).
