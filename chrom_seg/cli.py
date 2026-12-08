"""Command-line interface for training and prediction."""

from __future__ import annotations

import argparse
import logging

from .pipeline import load_model, predict, train_model
from .templates import (
    build_init_values,
    prompt_predict_values,
    prompt_train_values,
    render_init_template,
)


LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def configure_logging(level: str) -> None:
    """Configure concise command-line progress messages on standard error."""

    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chrom-seg",
        description="Two-step accessory/ARM-PERI-CENT chromosome segmentation",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser(
        "train", help="train a shared three-state HSMM from a YAML configuration"
    )
    train.add_argument("--config", required=True, help="training YAML")
    train.add_argument("--output", required=True, help="output model JSON")

    prediction = commands.add_parser(
        "predict", help="predict one sample using a trained model JSON"
    )
    prediction.add_argument("--config", required=True, help="prediction YAML")
    prediction.add_argument("--model", required=True, help="trained model JSON")
    prediction.add_argument("--output", required=True, help="output BED9")
    for command in (train, prediction):
        command.add_argument(
            "--torch-threads", "--threads",
            dest="torch_threads",
            type=int,
            help="number of CPU threads used by Torch numerical kernels",
        )

    init_train = commands.add_parser(
        "init-train", help="render the packaged training YAML template"
    )
    init_predict = commands.add_parser(
        "init-predict", help="render the packaged prediction YAML template"
    )
    for initializer in (init_train, init_predict):
        initializer.add_argument("--output", required=True, help="rendered YAML output")
        initializer.add_argument(
            "--prompt", action="store_true",
            help="interactively fill values not supplied with --set",
        )
        initializer.add_argument(
            "--set",
            dest="assignments",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="set or override a template variable; may be repeated",
        )
    init_predict.add_argument(
        "--model", required=True,
        help="trained model JSON used to populate the expected prediction tracks",
    )
    for command in (train, prediction, init_train, init_predict):
        command.add_argument(
            "--log-level",
            choices=LOG_LEVELS,
            default="INFO",
            help="progress-message verbosity (default: INFO)",
        )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    if getattr(args, "torch_threads", None) is not None and args.torch_threads < 1:
        parser.error("--torch-threads must be positive")
    if args.command == "train":
        train_model(args.config, args.output, torch_threads=args.torch_threads)
    elif args.command == "predict":
        predict(args.config, args.model, args.output, torch_threads=args.torch_threads)
    else:
        try:
            kind = "train" if args.command == "init-train" else "predict"
            initial_values = None
            if kind == "predict":
                model = load_model(args.model)
                initial_values = {
                    "model_path": args.model,
                    "core_tracks": list(model["core_tracks"]),
                    "accessory_tracks": list(model["accessory_tracks"]),
                }
            values = build_init_values(kind, initial_values, args.assignments)
            if args.prompt:
                values = (
                    prompt_train_values(values)
                    if kind == "train"
                    else prompt_predict_values(values)
                )
            render_init_template(kind, args.output, values=values)
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
