"""Publication-only features and dated citation features at a fixed age."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from math import log1p
import re

from paper_quality.aggregation.contributions import ContributionSummary, summarize_contributions
from paper_quality.citation_quality.weighting import CitationEvidence, citation_evidence
from paper_quality.data.schema import Citation, Dataset, Paper
from paper_quality.features.leakage import check_no_leakage


_WORD = re.compile(r"\b\w+\b")


@dataclass(frozen=True)
class Snapshot:
    paper: Paper
    through: date
    text: str
    abstract_word_count: int
    structured: dict[str, float | str]
    evidence: CitationEvidence
    contributions: ContributionSummary
    # Latest source date per field when the source provides finer-grained provenance.
    field_availability: Mapping[str, date] = field(default_factory=dict)


def index_citations(dataset: Dataset) -> dict[str, list[Citation]]:
    by_paper: dict[str, list[Citation]] = defaultdict(list)
    for citation in dataset.citations:
        by_paper[citation.paper_id].append(citation)
    return dict(by_paper)


def eligible_citations(
    paper: Paper, citations: Sequence[Citation], age_days: int,
) -> list[Citation]:
    if age_days < 0:
        raise ValueError("Snapshot age cannot be negative")
    through = paper.published_on + timedelta(days=age_days)
    contribution_ids = {contribution.id for contribution in paper.contributions}
    eligible = []
    for citation in citations:
        if citation.paper_id != paper.id or citation.observed_on > through:
            continue
        if citation.observed_on < paper.published_on:
            raise ValueError(f"Citation of {paper.id} predates publication")
        if age_days == 0 and citation.observed_on >= paper.published_on:
            continue
        if citation.contribution_id is not None and citation.contribution_id not in contribution_ids:
            raise ValueError(f"Unknown contribution {citation.contribution_id!r} on {paper.id}")
        eligible.append(citation)
    return eligible


def make_snapshot(
    paper: Paper, citations: Sequence[Citation], age_days: int, citation_weights: dict[str, float],
) -> Snapshot:
    visible = eligible_citations(paper, citations, age_days)
    through = paper.published_on + timedelta(days=age_days)
    evidence = citation_evidence(visible, through, citation_weights)
    contributions = summarize_contributions(paper, evidence)
    context = paper.context
    prior_publications = context.author_prior_publications if context else None
    field_share = context.venue_prior_field_share if context else None
    words = len(_WORD.findall(paper.abstract))
    structured = {
        "field": paper.field,
        "abstract_length": log1p(words),
        "prior_publications": log1p(prior_publications or 0),
        "prior_publications_missing": float(prior_publications is None),
        "venue_field_share": field_share or 0.0,
        "venue_field_share_missing": float(field_share is None),
        "contribution_count": log1p(len(contributions.items)),
        "weighted_citations": log1p(evidence.total_weight),
        "max_attributed_weight": log1p(contributions.max_attributed_weight),
        "mean_attributed_weight": log1p(contributions.mean_attributed_weight),
        "unattributed_weight": log1p(contributions.unattributed_weight),
    }
    for kind, count in Counter(item.kind for item in contributions.items).items():
        structured[f"contribution:{kind}"] = log1p(count)
    for function, count in evidence.function_counts.items():
        structured[f"citation:{function}"] = log1p(count * citation_weights[function])

    text = "\n".join((paper.title, paper.abstract, *(item.description for item in paper.contributions)))
    if not _WORD.search(text):
        text = "__empty_text__"
    snapshot = Snapshot(paper, through, text, words, structured, evidence, contributions)
    check_no_leakage(snapshot, None)
    return snapshot
