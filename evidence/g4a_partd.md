# G4a Part D evidence

The scripts ran from the repository root in the Cloud sandbox with the G4a working-tree changes present. Each process exited with status 0. This commit contains the evidence only.

## 1. Field-side leakage

```python
from dataclasses import replace

from paper_quality.config import load_config
from paper_quality.data.schema import Citation
from paper_quality.data.synthetic import generate_dataset
from paper_quality.errors import LeakageError
from paper_quality.features.snapshots import make_snapshot
from paper_quality.models.assessor import fit_assessor

config = load_config("configs/default.toml")
dataset = generate_dataset(seed=42, papers_per_field_year=10)
assessor = fit_assessor(dataset, config)
paper = next(paper for paper in dataset.papers if paper.published_on >= assessor.available_on)
field = "citation_count_at_3y"
available_on = paper.published_on.replace(year=paper.published_on.year + 3)
late_citations = tuple(
    Citation(paper.id, f"late-{index}", available_on, function="method")
    for index in range(12)
)

try:
    snapshot = make_snapshot(paper, late_citations, 0, config.citation_weights)
    contaminated = replace(
        snapshot,
        structured={**snapshot.structured, field: float(len(late_citations))},
        field_availability={field: available_on},
    )
    assessment = assessor.assess(contaminated.paper, late_citations, contaminated.through)
except LeakageError as exc:
    print(f"EXCEPTION: {type(exc).__name__} | {exc}")
else:
    print(
        f"DID NOT FIRE: Assessor.assess builds its own Day 0 snapshot at "
        f"{assessment.evidence_through} and accepts no input for {field} "
        f"(available {contaminated.field_availability[field]}); "
        f"the late citations contributed weight {assessment.weighted_citations}."
    )
```

```text
DID NOT FIRE: Assessor.assess builds its own Day 0 snapshot at 2021-11-23 and accepts no input for citation_count_at_3y (available 2024-11-23); the late citations contributed weight 0.0.
```

### Architecture finding

`make_snapshot` and `Assessor.assess` accept paper and citation records and build the feature dictionary internally. The public API therefore has no path for injecting `citation_count_at_3y` as a feature. The field-side check in `check_no_leakage` protects against future refactors that introduce an external feature source. The unit test [`test_snapshot_with_outcome_field_raises`](../tests/test_leakage.py) verifies the field-side logic on a real snapshot with a prohibited outcome field.

fired at: n/a (no public injection path); unit test covers the logic.

`grep -nE "mock|patch|monkeypatch" /tmp/ce1_field.py` exited 1. Stdout was empty.

## 2. Split leakage

Training spans 2009–2021, calibration spans 2017–2018, and testing spans 2021–2023. Training and testing share 2021. The constructor rejects the protocol before cohort selection.

```python
from dataclasses import replace

from paper_quality.config import load_config
from paper_quality.data.synthetic import generate_dataset
from paper_quality.temporal.splits import fitting_cohorts

protocol = load_config("configs/default.toml").protocol
dataset = generate_dataset(seed=42, papers_per_field_year=10)
training_years = (protocol.training_years[0], protocol.test_years[0])
try:
    fitting_cohorts(dataset, replace(protocol, training_years=training_years))
except ValueError as exc:
    print(f"EXCEPTION: {type(exc).__name__} | {exc}")
else:
    print(f"DID NOT FIRE: training ends and testing starts in {training_years[1]}.")
```

```text
EXCEPTION: ValueError | Training, calibration and test years must be disjoint and ordered
```

fired at [paper_quality/config.py:28](../paper_quality/config.py#L28)

`grep -nE "mock|patch|monkeypatch" /tmp/ce2_split.py` exited 1. Stdout was empty.

## 3. Aggregation reconciliation

The real citation evidence contains a weight of 1.1 assigned to a contribution ID absent from the paper.

```python
from datetime import date
from math import fsum

from paper_quality.aggregation.contributions import summarize_contributions
from paper_quality.citation_quality.weighting import CitationEvidence, WeightedCitation
from paper_quality.data.schema import Contribution, Paper

paper = Paper(
    "p", "A method", "An abstract.", "methods", date(2021, 1, 1),
    contributions=(Contribution("known", "method", "A method."),),
)
evidence = CitationEvidence((
    WeightedCitation("citing-paper", date(2021, 2, 1), "method", 1.1, "missing"),
))
try:
    summary = summarize_contributions(paper, evidence)
except (ValueError, AssertionError) as exc:
    print(f"EXCEPTION: {type(exc).__name__} | {exc}")
else:
    actual = fsum(row.weighted_citations for row in summary.items) + summary.unattributed_weight
    print(
        f"DID NOT FIRE: summarize_contributions returned actual weight {actual}; "
        f"expected selected citation weight {evidence.total_weight} (tolerance 1e-9)."
    )
```

```text
DID NOT FIRE: summarize_contributions returned actual weight 0.0; expected selected citation weight 1.1 (tolerance 1e-9).
```

DID NOT FIRE. The [aggregation builder](../paper_quality/aggregation/contributions.py#L61) returns the mismatched summary. The reconciliation assertion is in the [demo contract test](../tests/test_contracts.py#L34).

`grep -nE "mock|patch|monkeypatch" /tmp/ce3_aggregation.py` exited 1. Stdout was empty.
