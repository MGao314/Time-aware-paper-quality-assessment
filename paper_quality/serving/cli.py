"""Command-line entry points for fixture generation, evaluation, and scoring."""

import argparse
from dataclasses import asdict
from datetime import date
import json
import sys

from paper_quality.config import load_config
from paper_quality.data.io import load_dataset, save_dataset
from paper_quality.data.synthetic import generate_dataset
from paper_quality.evaluation.protocol import backtest, evaluate
from paper_quality.features.snapshots import index_citations
from paper_quality.models.assessor import fit_assessor


def _write_json(payload: dict) -> None:
    json.dump(payload, sys.stdout, default=date.isoformat, indent=2, allow_nan=False)
    sys.stdout.write("\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Time-aware paper assessment prototype")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="write a deterministic synthetic dataset")
    generate.add_argument("--output", required=True)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--first-year", type=int, default=2009)
    generate.add_argument("--last-year", type=int, default=2023)
    generate.add_argument("--papers-per-field-year", type=int, default=36)
    generate.add_argument("--horizon-days", type=int, default=730)

    demo = commands.add_parser("demo", help="evaluate synthetic cohorts matching the configured years")
    demo.add_argument("--config", default="configs/default.toml")
    demo.add_argument("--papers-per-field-year", type=int, default=36)

    evaluation = commands.add_parser("evaluate", help="evaluate a JSON dataset on dated held-out cohorts")
    evaluation.add_argument("--config", default="configs/default.toml")
    evaluation.add_argument("--dataset", required=True)

    rolling = commands.add_parser("backtest", help="refit and evaluate multiple dated model vintages")
    rolling.add_argument("--config", action="append", required=True, help="repeat for each vintage")
    rolling.add_argument("--dataset", required=True)

    score = commands.add_parser("score", help="assess a paper at its latest available checkpoint")
    score.add_argument("--config", default="configs/default.toml")
    score.add_argument("--dataset", required=True)
    score.add_argument("--paper-id", required=True)
    score.add_argument("--as-of", type=date.fromisoformat, required=True)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.command == "generate":
            save_dataset(generate_dataset(
                args.seed, args.first_year, args.last_year, args.papers_per_field_year,
                args.horizon_days,
            ), args.output)
            return
        if args.command == "backtest":
            _write_json(backtest(load_dataset(args.dataset), [load_config(path) for path in args.config]))
            return
        config = load_config(args.config)
        if args.command == "demo":
            dataset = generate_dataset(
                config.model.seed, config.protocol.training_years[0], config.protocol.test_years[1],
                args.papers_per_field_year, config.protocol.outcome_horizon_days,
            )
            _write_json(evaluate(dataset, config))
            return

        dataset = load_dataset(args.dataset)
        if args.command == "evaluate":
            _write_json(evaluate(dataset, config))
            return
        paper = next((paper for paper in dataset.papers if paper.id == args.paper_id), None)
        if paper is None:
            raise ValueError(f"Unknown paper ID {args.paper_id!r}")
        citations = index_citations(dataset).get(paper.id, ())
        _write_json(asdict(fit_assessor(dataset, config).assess(paper, citations, args.as_of)))
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
