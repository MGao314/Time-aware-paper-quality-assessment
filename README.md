# Time-aware paper quality assessment

This research prototype estimates where a paper's future outcome may rank among papers in the same field and publication year. A score of `0.70` estimates the 70th percentile for the configured outcome. The score depends on the outcome definition, the supplied cohort, and the model vintage. Scores include a nominal prediction interval or an explicit insufficient-evidence status.

## Run the prototype

Use Python 3.11 or newer. Run these commands from the repository root. The demo generates its own data.

```sh
python -m pip install -e .
paper-quality demo > /tmp/paper-quality-report.json
python -m unittest discover -s tests -v
```

Generate a reusable fixture and score the same synthetic paper at publication and one year later.

```sh
paper-quality generate --output /tmp/papers.json
paper-quality evaluate --dataset /tmp/papers.json > /tmp/paper-quality-report.json
paper-quality score --dataset /tmp/papers.json --paper-id theory-2021-000 --as-of 2021-06-11
paper-quality score --dataset /tmp/papers.json --paper-id theory-2021-000 --as-of 2022-06-11
```

Refit two dated vintages and compare their reports on shared held-out publication years.

```sh
paper-quality backtest --dataset /tmp/papers.json \
  --config configs/earlier.toml --config configs/default.toml \
  > /tmp/paper-quality-backtest.json
```

`python -m paper_quality` provides the same CLI. The configuration paths default to `configs/default.toml` for `demo`, `evaluate` and `score`. Each score command refits the lightweight models from the supplied data and configuration.

## Scoring and citation evidence

- Publication inputs are title, abstract, contribution descriptions, field, and optional dated context about prior author publications and the venue's historical field mix. The ridge baseline uses sparse TF-IDF and structured features. The logistic preference baseline learns from pairs within the same field and publication year, skips tied outcomes, and limits sampled pairs per cohort.
- Each model is trained at a fixed paper age. The default checkpoints are 0, 180, and 365 days. Scoring uses the latest completed checkpoint and includes only evidence observed through that day. The response reports both the requested date and the evidence cutoff. Scores can move up or down as the available evidence and checkpoint model change.
- An explicit function annotation takes precedence over the rule-based English context classifier. A citing paper contributes its strongest visible context once. The default weights are 0.15 for review mentions, 0.30 for background, 0.75 for result use, 1.10 for method use, 1.60 for deep use, and 0 for unknown contexts. These are configuration choices and can be changed in TOML.
- Supplied contributions retain their IDs and types. If the abstract supplies the only contribution information, the prototype looks for conceptual and proof cues and otherwise reports a generic contribution. The score uses contribution types and counts, the maximum and mean attributed citation weight, and a separate unattributed weight. The response shows the individual contributions and aggregate evidence.
- Each checkpoint has a pooled residual interval fitted on a later calibration split. The model withholds the point score for short or missing abstracts, insufficient field or interval calibration, or wide intervals. A wide interval can still appear in the response. Nominal coverage is measured separately from observed coverage because cohorts are dependent and the data distribution can shift.

## Input data

Use a UTF-8 JSON object containing `papers`, `citations`, and `outcomes` arrays. This example shows one record in each array. Fitting and evaluation require multiple complete cohorts across the configured years.

```json
{
  "papers": [
    {
      "id": "paper-1",
      "title": "A shorter proof of a spectral inequality",
      "abstract": "We give a simple proof that unifies two approaches and clarifies the role of compactness.",
      "field": "theory",
      "published_on": "2021-06-11",
      "context": {
        "as_of": "2021-06-10",
        "author_prior_publications": 3,
        "venue_prior_field_share": 0.72
      },
      "contributions": [
        {"id": "proof", "kind": "proof", "description": "A shorter proof using compactness."}
      ]
    }
  ],
  "citations": [
    {
      "paper_id": "paper-1",
      "citing_paper_id": "paper-2",
      "observed_on": "2021-07-18",
      "context": "We extend the proof to a larger class of operators.",
      "contribution_id": "proof"
    }
  ],
  "outcomes": [
    {"paper_id": "paper-1", "value": 2.4, "observed_on": "2023-06-11"}
  ]
}
```

- Use stable, unique paper IDs and consistent field labels. Contribution IDs are unique within each paper. Supported kinds are `conceptual`, `proof`, `method`, `empirical`, `resource`, and `other`. Use metadata, abstract text, and contribution descriptions available by publication day. `context` and `contributions` are optional.
- A citation's `observed_on` is when the specific context, function annotation, and attribution were available. The `function` and `contribution_id` fields are optional. An external citing ID is accepted. A cited ID must identify a supplied paper. Empty citation context is allowed and becomes `unknown` without a function annotation.
- Define the fixed-horizon outcome externally and use values where higher is preferred. For example, collect a later expert rubric or measure downstream use over a predeclared window following the latest input checkpoint. The default horizon is 730 days. `observed_on` must be at or after that horizon and records when the label became available. A paper being scored can omit its outcome.

## Temporal evaluation

The default vintage trains on 2009–2014 papers with labels available before 2017, calibrates on 2017–2018 papers with labels available before 2021, and tests on 2021–2023 papers with labels available before January 1, 2026. These dates are exclusive cutoffs for labels. Calendar gaps allow outcomes to mature. Each field-and-year cohort needs a configured minimum size and a mature outcome for every supplied member. Cohorts that fail either condition are reported and excluded in full. Targets use within-cohort midranks, scaled to `[0, 1]`.

The predictor and ranker give newer training cohorts more weight. The half-life is configurable. A frozen vintage measures performance decay on successively later cohorts. A rolling backtest changes the effective training data at each vintage and evaluates each model using its own availability cutoffs. Prefer matched field-and-year test cohorts when comparing vintages whose test windows overlap.

Reports include percentile mean absolute error, cohort-macro Spearman correlation, pairwise accuracy and Brier score, prediction interval coverage and width, abstention, and released-score performance. Yearly reports also include changes from the first held-out year, vocabulary drift, and mean weighted citation drift. The logistic preference probabilities are evaluated directly, and the split-conformal intervals calibrate the percentile predictor.

With the default fixture, the synthetic relationship between terminology and the outcome is deliberately reversed over time. The values below are test results for the default vintage, with both fields included.

| Test year | Pairwise accuracy at publication | Pairwise accuracy at day 365 | Publication interval coverage |
| --- | ---: | ---: | ---: |
| 2021 | 69.4% | 69.3% | 78.3% |
| 2022 | 52.9% | 62.1% | 64.1% |
| 2023 | 48.0% | 57.5% | 55.4% |

The fixture's independently generated endpoint and deliberate shift exercise the evaluation protocol. Performance on real papers, the citation rules, and the default weights remain unvalidated.

## AI assistance

OpenAI Codex assisted with drafting the specification, implementing the prototype, and writing tests. The assessment pipeline runs locally using the statistical models and citation rules described above.

## Repository layout

```text
paper_quality/
  data/                 schemas, JSON I/O, seeded synthetic fixtures
  features/             sparse text and structured snapshot features
  citation_quality/     context classification and weighted evidence
  aggregation/          contribution-level attribution and summaries
  models/               percentile predictor, pairwise ranker, assessor
  temporal/             cohort splitting, intervals, drift diagnostics
  evaluation/           ranking metrics, held-out evaluation, backtests
  serving/              command-line interface
configs/                two dated reference configurations
tests/                  feature, temporal, and end-to-end tests
```
