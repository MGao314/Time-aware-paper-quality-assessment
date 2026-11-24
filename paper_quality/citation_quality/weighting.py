"""As-of citation classification and weighting."""

from collections import Counter
from dataclasses import dataclass
from datetime import date
from math import fsum
from typing import Iterable

from paper_quality.citation_quality.classifier import classify_context
from paper_quality.data.schema import Citation


@dataclass(frozen=True)
class WeightedCitation:
    citing_paper_id: str
    observed_on: date
    function: str
    weight: float
    contribution_id: str | None


@dataclass(frozen=True)
class CitationEvidence:
    citations: tuple[WeightedCitation, ...]

    @property
    def function_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(item.function for item in self.citations).items()))

    @property
    def total_weight(self) -> float:
        return fsum(item.weight for item in self.citations)


def citation_evidence(
    citations: Iterable[Citation], through: date, weights: dict[str, float],
) -> CitationEvidence:
    strongest = {}
    for citation in citations:
        if citation.observed_on > through:
            continue
        function = citation.function or classify_context(citation.context)
        evidence = WeightedCitation(
            citation.citing_paper_id, citation.observed_on, function, weights[function],
            citation.contribution_id,
        )
        # Ties prefer attributed evidence, then the earliest observation, then lexical order.
        key = (-evidence.weight, evidence.contribution_id is None, evidence.observed_on,
               evidence.function, evidence.contribution_id or "")
        previous = strongest.get(evidence.citing_paper_id)
        if previous is None or key < previous[0]:
            strongest[evidence.citing_paper_id] = (key, evidence)
    return CitationEvidence(tuple(record[1] for _, record in sorted(strongest.items())))
