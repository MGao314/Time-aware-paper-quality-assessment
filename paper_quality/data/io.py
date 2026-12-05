"""Read and write a portable JSON dataset."""

from dataclasses import asdict
from datetime import date
import json
from pathlib import Path

from paper_quality.data.schema import (
    Citation, Contribution, Dataset, Outcome, Paper, PublicationContext,
)


def _with_date(record: dict, key: str) -> dict:
    return {**record, key: date.fromisoformat(record[key])}


def _paper(record: dict) -> Paper:
    context = record.get("context")
    return Paper(**{
        **_with_date(record, "published_on"),
        "context": PublicationContext(**_with_date(context, "as_of")) if context else None,
        "contributions": tuple(Contribution(**item) for item in record.get("contributions", ())),
    })


def load_dataset(path: str | Path) -> Dataset:
    with Path(path).open(encoding="utf-8") as file:
        payload = json.load(file)
    return Dataset(
        papers=tuple(_paper(record) for record in payload["papers"]),
        citations=tuple(Citation(**_with_date(record, "observed_on"))
                        for record in payload.get("citations", ())),
        outcomes=tuple(Outcome(**_with_date(record, "observed_on"))
                       for record in payload.get("outcomes", ())),
    )


def save_dataset(dataset: Dataset, path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as file:
        json.dump(asdict(dataset), file, default=date.isoformat, indent=2, allow_nan=False)
        file.write("\n")
