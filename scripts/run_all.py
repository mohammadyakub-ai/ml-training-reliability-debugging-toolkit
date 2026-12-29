#!/usr/bin/env python3
"""Run the full deterministic experiment suite and write reports and plots.

Usage (from the repository root):
    .venv/bin/python scripts/run_all.py
    .venv/bin/python scripts/run_all.py --config configs/experiments.yaml --results-dir results
    .venv/bin/python scripts/run_all.py --skip-resume-check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from mlreliability.config import ConfigError
    from mlreliability.experiments import run_experiments_from_file
    from mlreliability.reporting import compare_text, generate_plots, write_all_reports
except ModuleNotFoundError as exc:  # pragma: no cover - helpful setup error
    print(
        "error: mlreliability is not installed in this Python environment. "
        "Activate the project virtualenv or run: pip install -e .\n"
        f"original error: {exc}",
        file=sys.stderr,
    )
    raise SystemExit(2) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        default="configs/experiments.yaml",
        help="Experiment suite YAML (default: configs/experiments.yaml)",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Output directory for results, reports and plots (default: results)",
    )
    parser.add_argument(
        "--skip-resume-check",
        action="store_true",
        help="Skip the pause/resume equivalence verification step",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = Path(args.config)
    results_dir = Path(args.results_dir)
    try:
        results = run_experiments_from_file(
            config_path,
            results_dir,
            include_resume_check=not args.skip_resume_check,
        )
        written = write_all_reports(results, results_dir)
        plot_paths = generate_plots(results, results_dir / "plots")
    except (ConfigError, RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(compare_text(results))
    print()
    print("Reports written:")
    for key, path in written.items():
        print(f"  {key}: {path}")
    print("Plots written:")
    for path in plot_paths:
        print(f"  {path}")
    resume = results.get("resume_verification")
    if resume is not None:
        print(
            f"Resume verification passed: {resume['passed']} "
            f"(max param diff={resume['max_parameter_abs_diff']:.3g})"
        )
    print(f"Done. Results directory: {results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
