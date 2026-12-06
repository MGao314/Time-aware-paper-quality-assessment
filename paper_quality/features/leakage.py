"""Validate snapshot inputs against the early-feature and availability rules."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from paper_quality.data.schema import CITATION_FUNCTIONS, CONTRIBUTION_KINDS, Outcome
from paper_quality.errors import LeakageError

if TYPE_CHECKING:
    from paper_quality.features.snapshots import Snapshot


@dataclass(frozen=True)
class SplitContext:
    """Requests for additional identity checks that need schema support."""

    check_author_overlap: bool = False
    check_cross_paper_contributions: bool = False


_HISTORY_FEATURES = frozenset({
    "prior_publications", "prior_publications_missing", "venue_field_share",
    "venue_field_share_missing",
})
_HISTORY_FIELDS = _HISTORY_FEATURES | {
    "Paper.context.author_prior_publications", "Paper.context.venue_prior_field_share",
}
_PUBLICATION_FEATURES = _HISTORY_FEATURES | {
    "field", "abstract_length", "contribution_count",
    *(f"contribution:{kind}" for kind in CONTRIBUTION_KINDS),
}
_PUBLICATION_FIELDS = _PUBLICATION_FEATURES | _HISTORY_FIELDS | {
    "Paper.title", "Paper.abstract", "Paper.field", "Paper.id", "Paper.published_on",
    "Paper.context.as_of", "Paper.contributions[].id", "Paper.contributions[].kind",
    "Paper.contributions[].description", "text", "abstract_word_count",
}
_CITATION_TOTALS = frozenset({
    "weighted_citations", "max_attributed_weight", "mean_attributed_weight", "unattributed_weight",
})
_CITATION_FEATURES = _CITATION_TOTALS | {f"citation:{kind}" for kind in CITATION_FUNCTIONS}
_CITATION_FIELDS = _CITATION_FEATURES | {
    "Citation.paper_id", "Citation.citing_paper_id", "Citation.observed_on", "Citation.context",
    "Citation.function", "Citation.contribution_id",
}


def check_no_leakage(snapshot: "Snapshot", split_context: SplitContext | None) -> None:
    """Reject non-whitelisted features and evidence outside its source cutoff."""
    paper = snapshot.paper
    published_on = paper.published_on
    through = snapshot.through
    context = paper.context
    day_zero = through == published_on

    if published_on > through:
        raise LeakageError("Paper.published_on", published_on, f"after cutoff {through}")
    if context is not None and context.as_of > published_on:
        raise LeakageError("Paper.context.as_of", context.as_of, f"after publication {published_on}")

    for citation in snapshot.evidence.citations:
        observed_on = citation.observed_on
        if observed_on < published_on:
            raise LeakageError("Citation.observed_on", observed_on, f"before publication {published_on}")
        if day_zero or observed_on > through:
            boundary = "Day 0 excludes citations" if day_zero else f"after cutoff {through}"
            raise LeakageError("Citation.observed_on", observed_on, boundary)

    day_zero_placeholders = set()
    for name, value in snapshot.structured.items():
        if isinstance(value, Outcome):
            raise LeakageError(f"{name}: Outcome.value", value.observed_on, "outcomes cannot be features")
        if name in _PUBLICATION_FEATURES or (not day_zero and name in _CITATION_FEATURES):
            continue
        # The Day 0 encoder already receives these four constants with no selected citations.
        if day_zero and name in _CITATION_TOTALS and value == 0.0:
            day_zero_placeholders.add(name)
            continue
        raise LeakageError(name, snapshot.field_availability.get(name), "outside the feature whitelist")

    if day_zero:
        summary = snapshot.contributions
        for name in ("max_attributed_weight", "mean_attributed_weight", "unattributed_weight"):
            if getattr(summary, name) != 0.0:
                raise LeakageError(name, snapshot.field_availability.get(name), "Day 0 excludes citation weight")

    for name, available_on in snapshot.field_availability.items():
        if name in _HISTORY_FIELDS and context is not None:
            deadline = context.as_of
        elif name in _PUBLICATION_FIELDS or name in day_zero_placeholders:
            deadline = published_on
        elif not day_zero and name in _CITATION_FIELDS:
            deadline = through
        else:
            raise LeakageError(name, available_on, "outside the feature whitelist")
        if available_on > deadline:
            raise LeakageError(name, available_on, f"after cutoff {deadline}")

    if split_context is not None:
        if split_context.check_author_overlap:
            raise NotImplementedError(
                "author-level split leakage check requires stable author IDs; see KNOWN_ISSUES.md"
            )
        if split_context.check_cross_paper_contributions:
            raise NotImplementedError(
                "cross-paper contribution leakage check requires a cross-paper contribution identifier; "
                "see KNOWN_ISSUES.md"
            )
