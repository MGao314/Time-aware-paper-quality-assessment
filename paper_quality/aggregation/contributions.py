"""Combine contribution evidence and preserve its attribution."""

from dataclasses import dataclass
from math import fsum
import re

from paper_quality.citation_quality.weighting import CitationEvidence
from paper_quality.data.schema import Paper


_FALLBACK_KINDS = {
    "conceptual": re.compile(r"\b(?:new (?:perspective|interpretation|understanding)|"
                             r"conceptual (?:account|explanation|framework)|"
                             r"unifying (?:view|perspective))\b", re.I),
    "proof": re.compile(r"\b(?:prove that|(?:simple|simpler|alternative|new) proof)\b", re.I),
}


@dataclass(frozen=True)
class ContributionSignal:
    id: str | None
    kind: str
    source: str
    weighted_citations: float


@dataclass(frozen=True)
class ContributionSummary:
    items: tuple[ContributionSignal, ...]
    unattributed_weight: float

    @property
    def max_attributed_weight(self) -> float:
        return max((item.weighted_citations for item in self.items), default=0.0)

    @property
    def mean_attributed_weight(self) -> float:
        if not self.items:
            return 0.0
        return fsum(item.weighted_citations for item in self.items) / len(self.items)


def check_contribution_reconciliation(
    items: tuple[ContributionSignal, ...], unattributed_weight: float, expected_weight: float,
) -> None:
    actual_weight = fsum(item.weighted_citations for item in items) + unattributed_weight
    if abs(actual_weight - expected_weight) <= 1e-9:
        return
    raise ValueError(f"Contribution weight mismatch (expected {expected_weight}, actual {actual_weight})")


def summarize_contributions(paper: Paper, evidence: CitationEvidence) -> ContributionSummary:
    attributed: dict[str, list[float]] = {}
    unattributed = []
    for citation in evidence.citations:
        if citation.contribution_id is None:
            unattributed.append(citation.weight)
        else:
            attributed.setdefault(citation.contribution_id, []).append(citation.weight)

    items = tuple(
        ContributionSignal(item.id, item.kind, "supplied", fsum(attributed.get(item.id, ())))
        for item in paper.contributions
    )
    if not items and paper.abstract.strip():
        # Surface explicit conceptual/proof cues without claiming a verified contribution.
        kinds = [kind for kind, pattern in _FALLBACK_KINDS.items() if pattern.search(paper.abstract)]
        items = tuple(ContributionSignal(None, kind, "abstract", 0.0)
                      for kind in kinds or ["other"])
    summary = ContributionSummary(items, fsum(unattributed))
    check_contribution_reconciliation(summary.items, summary.unattributed_weight, evidence.total_weight)
    return summary
