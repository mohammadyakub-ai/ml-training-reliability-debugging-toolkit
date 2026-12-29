"""Command-line interface for the ML Training Reliability & Debugging Toolkit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .checkpoint import CheckpointError, load_checkpoint
from .config import ConfigError, load_config
from .data import make_dataset
from .experiments import run_experiments_from_file
from .monitoring import InvalidInputError, parameter_report
from .reporting import (
    compare_text,
    generate_plots,
    json_safe,
    write_all_reports,
    write_recovery_summary,
    write_results_csv,
    write_failure_log,
)
from .training import TrainingEngine

DEFAULT_RESULTS_DIR = "results"
DEFAULT_TRAIN_CONFIG = "configs/default.yaml"
DEFAULT_EXPERIMENTS_CONFIG = "configs/experiments.yaml"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mlreliability.cli",
        description="ML Training Reliability & Debugging Toolkit",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Run a single reliable training job from a YAML config")
    train.add_argument("--config", default=DEFAULT_TRAIN_CONFIG, help="Path to YAML config")
    train.add_argument("--resume-from", default=None, help="Optional checkpoint path to resume training from")
    train.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, help="Directory for train_result.json")

    run_failures = sub.add_parser("run-failures", help="Run baseline and controlled failure experiments")
    run_failures.add_argument("--config", default=DEFAULT_EXPERIMENTS_CONFIG, help="Path to experiments YAML")
    run_failures.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, help="Directory for experiment outputs")

    compare = sub.add_parser("compare", help="Compare experiment results and refresh CSV/summary/failure log")
    compare.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, help="Directory containing experiment_results.json")

    plot = sub.add_parser("plot", help="Generate the four plots from experiment_results.json")
    plot.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, help="Directory containing experiment_results.json")

    run_all = sub.add_parser("run-all", help="Run experiments, reports and plots in the correct order")
    run_all.add_argument("--config", default=DEFAULT_EXPERIMENTS_CONFIG, help="Path to experiments YAML")
    run_all.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, help="Directory for all outputs")
    return parser


def _load_results(results_dir: str | Path) -> dict[str, Any]:
    path = Path(results_dir) / "experiment_results.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Results file not found: {path}. Run 'run-failures' or 'run-all' first."
        )
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Results file {path} is not valid JSON: {exc}") from exc


def _cmd_train(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.resume_from is not None:
        checkpoint = load_checkpoint(args.resume_from, map_location="cpu")
        if int(checkpoint["epoch"]) >= config.training.epochs:
            print(
                f"error: checkpoint is already at epoch {checkpoint['epoch']} and configured epochs "
                f"is {config.training.epochs}; increase training.epochs to resume further",
                file=sys.stderr,
            )
            return 2
    data = make_dataset(config.data)
    engine = TrainingEngine(config, run_name="train")
    try:
        summary = engine.train(data.train, data.val, resume_from=args.resume_from)
    except InvalidInputError as exc:
        raise InvalidInputError(str(exc)) from exc
    final_val = engine.evaluate_split(data.val, "val")
    test_eval = engine.evaluate_split(data.test, "test")
    final_params = parameter_report(engine.model)

    payload = {
        "summary": summary,
        "final_validation": final_val,
        "test_evaluation": test_eval,
        "final_parameters": final_params.to_dict(),
        "config": config.to_dict(),
    }
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / "train_result.json"
    output_path.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False) + "\n")

    print(
        f"train: completed {summary['completed_epochs']}/{summary['requested_epochs']} epochs; "
        f"best val loss={summary['best_val_loss']} at epoch {summary['best_epoch']}; "
        f"test loss={test_eval['loss']}; skipped updates={summary['skipped_optimizer_updates']}; "
        f"lr reductions={summary['num_lr_reductions']}; final params finite={final_params.finite}"
    )
    if config.checkpoint.enabled:
        print(f"checkpoints directory: {config.checkpoint.directory}")
    print(f"train result written to: {output_path}")
    return 0


def _cmd_run_failures(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    results = run_experiments_from_file(args.config, results_dir, include_resume_check=True)
    written = write_all_reports(results, results_dir)
    print(compare_text(results))
    print()
    print("Reports written:")
    for key, path in written.items():
        print(f"  {key}: {path}")
    resume = results.get("resume_verification")
    if resume:
        print(f"Resume verification passed: {resume['passed']} (max param diff={resume['max_parameter_abs_diff']:.3g})")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    results = _load_results(results_dir)
    write_results_csv(results, results_dir / "experiment_results.csv")
    write_failure_log(results, results_dir / "failure_log.json")
    write_recovery_summary(results, results_dir / "recovery_summary.md")
    print(compare_text(results))
    print()
    print(f"Comparison table: {len(results.get('experiments', {}))} experiments")
    print(f"CSV refreshed: {results_dir / 'experiment_results.csv'}")
    print(f"Failure log refreshed: {results_dir / 'failure_log.json'}")
    print(f"Recovery summary refreshed: {results_dir / 'recovery_summary.md'}")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    results = _load_results(results_dir)
    paths = generate_plots(results, results_dir / "plots")
    print("Plots written:")
    for path in paths:
        print(f"  {path}")
    return 0


def _cmd_run_all(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    results = run_experiments_from_file(args.config, results_dir, include_resume_check=True)
    written = write_all_reports(results, results_dir)
    print(compare_text(results))
    print()
    print("Reports written:")
    for key, path in written.items():
        print(f"  {key}: {path}")
    paths = generate_plots(results, results_dir / "plots")
    print("Plots written:")
    for path in paths:
        print(f"  {path}")
    resume = results.get("resume_verification")
    if resume:
        print(f"Resume verification passed: {resume['passed']} (max param diff={resume['max_parameter_abs_diff']:.3g})")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            return _cmd_train(args)
        if args.command == "run-failures":
            return _cmd_run_failures(args)
        if args.command == "compare":
            return _cmd_compare(args)
        if args.command == "plot":
            return _cmd_plot(args)
        if args.command == "run-all":
            return _cmd_run_all(args)
        parser.error(f"Unknown command {args.command!r}")
        return 2
    except (ConfigError, InvalidInputError, CheckpointError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # last-resort informative failure
        print(f"error: unexpected failure: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
