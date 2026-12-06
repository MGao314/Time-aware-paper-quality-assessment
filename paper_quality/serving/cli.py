"""Command-line entry points for fixture generation, evaluation, and scoring."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from datetime import date, timedelta
import json
import sys
from time import perf_counter
from types import FrameType

from paper_quality.config import Config, load_config
from paper_quality.data.io import load_dataset, save_dataset
from paper_quality.data.schema import Dataset
from paper_quality.data.synthetic import generate_dataset
from paper_quality.evaluation.protocol import backtest, evaluate
from paper_quality.features.encoder import FeatureEncoder
from paper_quality.features.snapshots import index_citations, make_snapshot
from paper_quality.models.assessor import Assessment, fit_assessor
from paper_quality.temporal.splits import held_out_cohorts


def _write_json(payload: dict) -> None:
    json.dump(payload, sys.stdout, default=date.isoformat, indent=2, allow_nan=False)
    sys.stdout.write("\n")
    sys.stdout.flush()


def _assessment_payload(assessment: Assessment) -> dict:
    payload = asdict(assessment)
    scored = assessment.status == "scored"
    payload["interval"] = assessment.interval if scored else None
    payload["coverage"] = assessment.nominal_coverage if scored else None
    payload["abstain_reasons"] = assessment.abstention_reasons
    payload["aggregation_method"] = (
        "Maximum and mean per-contribution citation weights, with unattributed weight reported separately"
    )
    return payload


def _demo_assessments(dataset: Dataset, config: Config) -> list[dict]:
    assessor = fit_assessor(dataset, config)
    citations = index_citations(dataset)
    age = timedelta(days=config.model.checkpoints_days[-1])
    examples = {}
    for cohort in held_out_cohorts(dataset, config.protocol).cohorts:
        for paper in cohort.papers:
            assessment = assessor.assess(paper, citations.get(paper.id, ()), paper.published_on + age)
            if assessment.status not in examples:
                examples[assessment.status] = _assessment_payload(assessment)
            if len(examples) == 2:
                return list(examples.values())
    return list(examples.values())


@contextmanager
def _time_demo() -> Iterator[None]:
    stages = {
        load_config.__code__: "data_load",
        generate_dataset.__code__: "data_load",
        make_snapshot.__code__: "feature_build",
        FeatureEncoder.fit_transform.__code__: "feature_build",
        FeatureEncoder.transform.__code__: "feature_build",
        fit_assessor.__code__: "model_fit",
        evaluate.__code__: "evaluation",
        _demo_assessments.__code__: "evaluation",
        _write_json.__code__: "report_write",
    }
    seconds = dict.fromkeys((*stages.values(), "overhead"), 0.0)
    active = ["overhead"]
    previous_profile = sys.getprofile()
    start = last = perf_counter()

    def track(frame: FrameType, event: str, _arg: object) -> None:
        nonlocal last
        if event not in ("call", "return"):
            return
        stage = stages.get(frame.f_code)
        if stage is None:
            return
        now = perf_counter()
        # Charge a nested stage exclusively so feature work is counted only once.
        seconds[active[-1]] += now - last
        last = now
        if event == "call":
            active.append(stage)
        else:
            active.pop()

    sys.setprofile(track)
    try:
        yield
    finally:
        sys.setprofile(previous_profile)
    end = perf_counter()
    seconds["overhead"] += end - last
    print(json.dumps({"wall_seconds": end - start, "stage_seconds": seconds}), file=sys.stderr)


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
    demo.add_argument("--timing", action="store_true", help="write per-stage wall times to stderr")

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
        if args.command == "demo":
            with _time_demo() if args.timing else nullcontext():
                config = load_config(args.config)
                dataset = generate_dataset(
                    config.model.seed, config.protocol.training_years[0], config.protocol.test_years[1],
                    args.papers_per_field_year, config.protocol.outcome_horizon_days,
                )
                report = evaluate(dataset, config)
                report["assessments"] = _demo_assessments(dataset, config)
                _write_json(report)
            return

        config = load_config(args.config)
        dataset = load_dataset(args.dataset)
        if args.command == "evaluate":
            _write_json(evaluate(dataset, config))
            return
        paper = next((paper for paper in dataset.papers if paper.id == args.paper_id), None)
        if paper is None:
            raise ValueError(f"Unknown paper ID {args.paper_id!r}")
        citations = index_citations(dataset).get(paper.id, ())
        assessment = fit_assessor(dataset, config).assess(paper, citations, args.as_of)
        _write_json(_assessment_payload(assessment))
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
