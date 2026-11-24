"""Dated inputs and publication-time metadata for the paper quality prototype."""

from dataclasses import dataclass
from datetime import date
import math


CONTRIBUTION_KINDS = frozenset({
    "conceptual", "proof", "method", "empirical", "resource", "other",
})
CITATION_FUNCTIONS = frozenset({
    "review_mention", "background", "result", "method", "deep_use", "unknown",
})


@dataclass(frozen=True)
class Contribution:
    id: str
    kind: str
    description: str

    def __post_init__(self) -> None:
        if not self.id or self.kind not in CONTRIBUTION_KINDS or not self.description.strip():
            raise ValueError("Contributions need an ID, a known kind and a description")


@dataclass(frozen=True)
class PublicationContext:
    as_of: date
    author_prior_publications: int | None = None
    venue_prior_field_share: float | None = None

    def __post_init__(self) -> None:
        if self.author_prior_publications is not None and self.author_prior_publications < 0:
            raise ValueError("Prior publication count cannot be negative")
        share = self.venue_prior_field_share
        if share is not None and not 0 <= share <= 1:
            raise ValueError("Venue field share must be in [0, 1]")


@dataclass(frozen=True)
class Paper:
    id: str
    title: str
    abstract: str
    field: str
    published_on: date
    context: PublicationContext | None = None
    contributions: tuple[Contribution, ...] = ()

    def __post_init__(self) -> None:
        if not self.id or not self.title.strip() or not self.field.strip():
            raise ValueError("Papers need an ID, title and field")
        if self.context and self.context.as_of > self.published_on:
            raise ValueError(f"Publication context for {self.id} must be dated by publication")
        if len({item.id for item in self.contributions}) != len(self.contributions):
            raise ValueError(f"Duplicate contribution ID on {self.id}")


@dataclass(frozen=True)
class Citation:
    paper_id: str
    citing_paper_id: str
    observed_on: date
    context: str = ""
    function: str | None = None
    contribution_id: str | None = None

    def __post_init__(self) -> None:
        if not self.paper_id or not self.citing_paper_id or self.paper_id == self.citing_paper_id:
            raise ValueError("A citation needs distinct cited and citing paper IDs")
        if self.function is not None and self.function not in CITATION_FUNCTIONS:
            raise ValueError(f"Unknown citation function {self.function!r}")


@dataclass(frozen=True)
class Outcome:
    paper_id: str
    value: float
    observed_on: date

    def __post_init__(self) -> None:
        if not self.paper_id or not math.isfinite(self.value):
            raise ValueError("An outcome needs a paper ID and finite numeric value")


@dataclass(frozen=True)
class Dataset:
    papers: tuple[Paper, ...]
    citations: tuple[Citation, ...] = ()
    outcomes: tuple[Outcome, ...] = ()

    def __post_init__(self) -> None:
        papers = {paper.id: paper for paper in self.papers}
        if len(papers) != len(self.papers):
            raise ValueError("Duplicate paper ID")
        if len({outcome.paper_id for outcome in self.outcomes}) != len(self.outcomes):
            raise ValueError("Duplicate paper outcome")
        for outcome in self.outcomes:
            if outcome.paper_id not in papers:
                raise ValueError(f"Unknown paper in outcome: {outcome.paper_id}")
        contributions = {paper.id: {item.id for item in paper.contributions} for paper in self.papers}
        for citation in self.citations:
            paper = papers.get(citation.paper_id)
            if paper is None:
                raise ValueError(f"Unknown cited paper: {citation.paper_id}")
            if citation.observed_on < paper.published_on:
                raise ValueError(f"Citation of {paper.id} predates publication")
            citing = papers.get(citation.citing_paper_id)
            if citing and citation.observed_on < citing.published_on:
                raise ValueError(f"Citation predates citing paper {citing.id}")
            if (citation.contribution_id is not None and
                    citation.contribution_id not in contributions[paper.id]):
                raise ValueError(f"Unknown contribution {citation.contribution_id!r} on {paper.id}")
