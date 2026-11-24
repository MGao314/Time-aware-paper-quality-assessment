"""Generate dated fixtures with confounded attention and vocabulary drift."""

from datetime import date, timedelta

import numpy as np

from paper_quality.data.schema import Citation, Contribution, Dataset, Outcome, Paper, PublicationContext


_FIELDS = {
    "theory": ("spectral inequalities", "graph decompositions", "variational estimates"),
    "methods": ("distribution shifts", "graph estimation", "adaptive resampling"),
}
_CITATION_CONTEXT = {
    "review_mention": "Our survey includes this paper among recent developments.",
    "background": "See also this prior work for background on the problem.",
    "result": "We confirm the main result under the same conditions.",
    "method": "We used the method to compute our estimates.",
    "deep_use": "We extend the framework to prove a stronger theorem.",
    "unknown": "Several papers discuss this issue.",
}


def generate_dataset(
    seed: int = 42, first_year: int = 2009, last_year: int = 2023,
    papers_per_field_year: int = 36, horizon_days: int = 730,
) -> Dataset:
    if not 1 <= first_year <= last_year < date.max.year or papers_per_field_year < 2:
        raise ValueError("Choose a valid year range and at least two papers per field/year")
    if horizon_days < 1 or seed < 0:
        raise ValueError("Horizon must be positive and seed nonnegative")
    if horizon_days + 159 > (date.max - date(last_year, 12, 31)).days:
        raise ValueError("Synthetic observation dates must fit in the calendar")
    rng = np.random.default_rng(seed)
    papers, citations, outcomes = [], [], []
    for year in range(first_year, last_year + 1):
        # Older terminology becomes progressively less informative in the test years.
        vocabulary_association = 1.4 - 0.85 * max(year - 2020, 0)
        for field, topics in _FIELDS.items():
            for index in range(papers_per_field_year):
                paper_id = f"{field}-{year}-{index:03d}"
                published = date(year, 1, 1) + timedelta(days=int(rng.integers(0, 365)))
                quality, attention = rng.normal(size=2)
                conceptual = rng.random() < 0.4
                kind = "conceptual" if conceptual else ("proof" if field == "theory" else "method")
                topic = topics[int(rng.integers(0, len(topics)))]
                fashionable = vocabulary_association * quality + 0.45 * attention + rng.normal() > 0
                terminology = "high capacity benchmark" if fashionable else "compact reference study"
                reliable = 0.8 * quality + rng.normal() > 0
                checks = ("Independent checks establish the boundary conditions and error controls."
                          if reliable else
                          "Preliminary estimates illustrate behavior on a selected example.")
                conceptual_description = "We offer a new perspective that unifies two existing accounts."
                core_description = {
                    "conceptual": conceptual_description,
                    "proof": "We give a simple proof of the central claim from elementary assumptions.",
                    "method": "We derive a procedure for estimating the quantities from local observations.",
                }[kind]
                contribution = Contribution("primary", kind, core_description)
                secondary = Contribution(
                    "secondary", "empirical", "A separate experiment compares cases across regimes.",
                )
                contributions = (contribution, secondary) if rng.random() < 0.55 else (contribution,)
                abstract = (
                    f"We study {topic} through a {terminology}. {core_description} {checks}"
                )
                if rng.random() < 0.075:
                    abstract = ""
                context = None
                if rng.random() < 0.9:
                    context = PublicationContext(
                        published if published == date.min else published - timedelta(days=1),
                        int(rng.poisson(np.exp(1.2 + 0.25 * attention))),
                        float(rng.beta(4, 3)),
                    )
                papers.append(Paper(
                    paper_id, f"A {terminology} of {topic}", abstract, field, published,
                    context, contributions,
                ))
                # Synthetic endpoint comes from a later rubric with independent noise.
                value = float(quality + 0.28 * conceptual + rng.normal(0, 0.35))
                outcomes.append(Outcome(paper_id, value, published + timedelta(days=horizon_days)))
                for serial in range(int(rng.poisson(np.exp(1.3 + 0.55 * attention)))):
                    use = 0.7 * quality + rng.normal()
                    if use > 1.0:
                        function = "deep_use"
                    elif use > 0.45:
                        function = "method"
                    elif use > 0.0:
                        function = "result"
                    else:
                        function = rng.choice(("background", "review_mention", "unknown")).item()
                    age = int(rng.integers(7, max(horizon_days + 160, 8)))
                    contribution_id = None
                    if function in {"result", "method", "deep_use"} and rng.random() < 0.8:
                        contribution_id = contributions[int(rng.integers(len(contributions)))].id
                    citations.append(Citation(
                        paper_id, f"citing-{paper_id}-{serial}", published + timedelta(days=age),
                        _CITATION_CONTEXT[function], function if serial % 2 else None, contribution_id,
                    ))
    return Dataset(tuple(papers), tuple(citations), tuple(outcomes))
