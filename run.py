"""Command-line entry point.

Usage:
    python run.py train                       # train, evaluate, save the pipeline
    python run.py predict [--input FILE]      # load the saved pipeline and predict
    python run.py all [--input FILE]          # train → save → reload check → predict
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from production_app.config import PROJECT_ROOT, ConfigError, get_settings
from production_app.logging_config import configure_logging, get_logger
from production_app.main import run_full_workflow, run_prediction, run_training
from production_app.model_service import (
    InvalidInputError,
    ModelNotFoundError,
    predictions_to_dicts,
)

DEFAULT_INPUT = PROJECT_ROOT / "examples" / "sample_input.json"


def build_parser() -> argparse.ArgumentParser:
    """Define the ``train`` / ``predict`` / ``all`` sub-commands."""
    parser = argparse.ArgumentParser(
        description="Breast Cancer Wisconsin classifier — training and inference."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="Train, evaluate and save the pipeline.")
    for name, text in (
        ("predict", "Predict with the saved pipeline (no retraining)."),
        ("all", "Train, save, verify the reload, then predict."),
    ):
        cmd = sub.add_parser(name, help=text)
        cmd.add_argument(
            "--input",
            type=Path,
            default=DEFAULT_INPUT,
            help="JSON file: one object or a list of objects keyed by feature name "
            f"(default: {DEFAULT_INPUT.relative_to(PROJECT_ROOT)}).",
        )
    return parser


def write_json(payload: object) -> None:
    """Emit the command's result on stdout (logs go to stderr)."""
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the chosen workflow and return a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        settings = get_settings()
    except ConfigError as exc:
        configure_logging("INFO")
        get_logger("cli").error("Configuration error: %s", exc)
        return 2

    configure_logging(settings.log_level)
    logger = get_logger("cli")

    try:
        if args.command == "train":
            outcome = run_training(settings)
            write_json(
                {
                    "model_path": str(outcome.model_path),
                    "metrics": {
                        k: v
                        for k, v in outcome.metrics.as_dict().items()
                        if k != "report"
                    },
                }
            )
        elif args.command == "predict":
            write_json(predictions_to_dicts(run_prediction(settings, args.input)))
        else:
            write_json(predictions_to_dicts(run_full_workflow(settings, args.input)))
    except ModelNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    except InvalidInputError as exc:
        logger.error("Invalid prediction input: %s", exc)
        return 1
    except Exception:
        # Unexpected: log the full traceback, then re-raise so it is never hidden.
        logger.exception("Unexpected failure in '%s' workflow", args.command)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
