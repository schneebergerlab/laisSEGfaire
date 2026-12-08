"""Training, model serialization, prediction, and BED9 output."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from .accessory import AccessoryTrackHSMM
from .config import load_yaml, parse_predict_config, parse_train_config
from .features import FeaturePreprocessor
from .io import BinnedSequence, load_sample
from .model import CompartmentHSMM, STATES


MODEL_FORMAT = "laisSEGfaire-two-step"
LEGACY_MODEL_FORMATS = {"chrom-seg-two-step"}
MODEL_VERSION = 1
LOGGER = logging.getLogger(__name__)


def configure_torch_threads(torch_threads: int | None) -> None:
    """Set Torch's CPU thread pool when the caller explicitly requests it."""

    if torch_threads is None:
        return
    torch_threads = int(torch_threads)
    if torch_threads < 1:
        raise ValueError("torch_threads must be positive")
    torch.set_num_threads(torch_threads)
    LOGGER.info("Torch CPU thread count set to %d", torch_threads)


def merge_segments(frame: pd.DataFrame) -> pd.DataFrame:
    """Merge adjacent labeled bins, omitting empty spans per chromosome."""

    rows = []

    def append_if_nonempty(
        chromosome: str, start: int | None, end: int | None, state: str | None
    ) -> None:
        """Keep BED intervals valid when overlay boundaries coincide."""

        if start is not None and end is not None and state is not None and end > start:
            rows.append((chromosome, start, end, state))

    for chromosome, group in frame.groupby("chromosome", sort=False):
        group = group.sort_values("start")
        start = previous_end = state = None
        for row in group.itertuples():
            if start is None:
                start, state = int(row.start), str(row.state)
            elif str(row.state) != state or int(row.start) != previous_end:
                append_if_nonempty(chromosome, start, previous_end, state)
                start, state = int(row.start), str(row.state)
            previous_end = int(row.end)
        if start is not None:
            append_if_nonempty(chromosome, start, previous_end, state)
    return pd.DataFrame(rows, columns=["chromosome", "start", "end", "state"])


def _accessory_predictions(
    sequences: list[BinnedSequence],
    specifications: dict[str, dict[str, Any]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return mutually exclusive accessory labels and structural masks."""

    if not specifications:
        return (
            [np.full(len(sequence.bins), "", dtype=object) for sequence in sequences],
            [np.ones(len(sequence.bins), dtype=bool) for sequence in sequences],
        )
    names = list(specifications)
    LOGGER.info("Calling accessory HSMMs: %s", ", ".join(names))
    detectors = {
        name: AccessoryTrackHSMM(name, specification)
        for name, specification in specifications.items()
    }
    labels, masks = [], []
    for sequence in sequences:
        predictions = [detectors[name].call(sequence) for name in names]
        calls = np.stack([prediction[0] for prediction in predictions])
        any_call = calls.any(axis=0)
        annotation = np.full(len(sequence.bins), "", dtype=object)
        overlap = calls.sum(axis=0) > 1
        only_call = any_call & ~overlap
        if only_call.any():
            annotation[only_call] = np.asarray(names, dtype=object)[
                np.argmax(calls[:, only_call], axis=0)
            ]
        if overlap.any():
            LOGGER.debug(
                "%s %s: calculating accessory posteriors for %d overlap bins",
                sequence.sample,
                sequence.chromosome,
                int(overlap.sum()),
            )
            probabilities = np.stack(
                [detectors[name].posterior(prediction[1]) for name, prediction in zip(names, predictions)]
            )
            winner = np.argmax(np.where(calls, probabilities, -np.inf), axis=0)
            annotation[overlap] = np.asarray(names, dtype=object)[winner[overlap]]
        labels.append(annotation)
        masks.append(~any_call)
        LOGGER.debug(
            "%s %s: accessory calls mask %d of %d bins",
            sequence.sample,
            sequence.chromosome,
            int(any_call.sum()),
            len(any_call),
        )
    return labels, masks


def _load_training_sequences(config: dict[str, Any]) -> list[BinnedSequence]:
    ordered_names = list(config["core_tracks"]) + list(config["accessory_tracks"])
    sequences = []
    for sample in config["samples"]:
        LOGGER.info("Loading training sample %s", sample["name"])
        tracks = {name: sample["tracks"][name] for name in ordered_names}
        sequences.extend(
            load_sample(
                sample["name"], tracks, config["bin_size"], config["chromosomes"]
            )
        )
    return sequences


def train_model(
    config_path: str | Path,
    output_path: str | Path,
    torch_threads: int | None = None,
) -> dict[str, Any]:
    """Train the structural HSMM and write every prediction parameter to JSON."""

    started = time.perf_counter()
    LOGGER.info("Training from %s", config_path)
    configure_torch_threads(torch_threads)
    raw_config, base_directory = load_yaml(config_path)
    config = parse_train_config(raw_config, base_directory)
    LOGGER.info(
        "Loaded configuration: %d sample(s), %d bp bins, %d core track(s), %d accessory track(s)",
        len(config["samples"]), config["bin_size"], len(config["core_tracks"]),
        len(config["accessory_tracks"]),
    )
    sequences = _load_training_sequences(config)
    LOGGER.info(
        "Loaded %d chromosome sequence(s) containing %d bins",
        len(sequences), sum(len(sequence.bins) for sequence in sequences),
    )
    _, structural_masks = _accessory_predictions(sequences, config["accessory_tracks"])
    masked_bins = sum((~mask).sum() for mask in structural_masks)
    if config["accessory_tracks"]:
        LOGGER.info("Accessory calls exclude %d bins from structural fitting", masked_bins)
    else:
        LOGGER.info("No accessory tracks configured; fitting all bins structurally")
    preprocessor = FeaturePreprocessor(config["core_tracks"])
    LOGGER.info("Fitting preprocessing for core tracks: %s", ", ".join(preprocessor.feature_names))
    transformed = preprocessor.fit_transform(
        sequences, observation_masks=structural_masks
    )

    settings = config["model"]
    minimum_bins = tuple(
        max(1, math.ceil(settings["min_segment_bp"][state] / config["bin_size"]))
        for state in STATES
    )
    maximum_bins = max(
        max(minimum_bins), math.ceil(settings["max_duration_bp"] / config["bin_size"])
    )
    duration_mean = max(1.0, settings["duration_mean_bp"] / config["bin_size"])
    LOGGER.info(
        "Fitting structural HSMM for up to %d iteration(s) "
        "(minimum segment durations ARM=%d, PERI=%d, CENT=%d; maximum %d bins)",
        settings["max_iterations"], *minimum_bins, maximum_bins,
    )
    model = CompartmentHSMM(
        feature_names=preprocessor.feature_names,
        initialization=config["initialization"],
        max_iter=settings["max_iterations"],
        tol=settings["tolerance"],
        student_t_dofs=settings["student_t_dofs"],
        transition_inertia=settings["transition_inertia"],
        random_state=settings["random_seed"],
        min_durations=minimum_bins,
        max_duration=maximum_bins,
        duration_means=(duration_mean,) * len(STATES),
        allowed_start_states=tuple(settings["allowed_start_states"]),
        allowed_end_states=tuple(settings["allowed_end_states"]),
    ).fit(transformed, observation_masks=structural_masks)

    document = {
        "format": MODEL_FORMAT,
        "version": MODEL_VERSION,
        "bin_size": config["bin_size"],
        "states": list(STATES),
        "core_tracks": config["core_tracks"],
        "accessory_tracks": config["accessory_tracks"],
        "initialization": config["initialization"],
        "colors": config["colors"],
        "preprocessing": preprocessor.to_dict(),
        "structural_hsmm": model.to_dict(),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(document, handle, indent=2, allow_nan=False)
        handle.write("\n")
    LOGGER.info(
        "Wrote trained model to %s (%.1f s elapsed)",
        output_path, time.perf_counter() - started,
    )
    return document


def load_model(path: str | Path) -> dict[str, Any]:
    LOGGER.debug("Loading model JSON from %s", path)
    with Path(path).open() as handle:
        document = json.load(handle)
    if document.get("format") not in LEGACY_MODEL_FORMATS | {MODEL_FORMAT}:
        raise ValueError(f"{path} is not a laisSEGfaire two-step model")
    if document.get("version") != MODEL_VERSION:
        raise ValueError(
            f"Unsupported model version {document.get('version')}; expected {MODEL_VERSION}"
        )
    if document.get("states") != list(STATES):
        raise ValueError("Model state order is invalid")
    return document


def _write_bed9(
    path: str | Path, segments: pd.DataFrame, colors: dict[str, str]
) -> None:
    bed = pd.DataFrame(
        {
            "chrom": segments["chromosome"],
            "chromStart": segments["start"].astype(int),
            "chromEnd": segments["end"].astype(int),
            "name": segments["state"],
            "score": 0,
            "strand": ".",
            "thickStart": segments["start"].astype(int),
            "thickEnd": segments["end"].astype(int),
            "itemRgb": [colors.get(state, "128,128,128") for state in segments["state"]],
        }
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bed.to_csv(path, sep="\t", index=False, header=False)


def predict(
    config_path: str | Path,
    model_path: str | Path,
    output_path: str | Path,
    torch_threads: int | None = None,
) -> pd.DataFrame:
    """Reconstruct a trained model and write one sample's calls as BED9."""

    started = time.perf_counter()
    LOGGER.info("Predicting from %s using model %s", config_path, model_path)
    configure_torch_threads(torch_threads)
    document = load_model(model_path)
    core_names = list(document["core_tracks"])
    accessory_names = list(document["accessory_tracks"])
    raw_config, base_directory = load_yaml(config_path)
    config = parse_predict_config(
        raw_config, base_directory, core_names, accessory_names
    )
    has_accessory = bool(set(config["tracks"]) - set(core_names))
    selected_names = core_names + (accessory_names if has_accessory else [])
    tracks = {name: config["tracks"][name] for name in selected_names}
    sequences = load_sample(
        config["name"], tracks, int(document["bin_size"]), config["chromosomes"]
    )
    LOGGER.info(
        "Loaded sample %s: %d chromosome sequence(s), %d bins",
        config["name"], len(sequences), sum(len(sequence.bins) for sequence in sequences),
    )

    accessory_specs = document["accessory_tracks"] if has_accessory else {}
    accessory_labels, structural_masks = _accessory_predictions(sequences, accessory_specs)
    if has_accessory:
        LOGGER.info(
            "Accessory calls exclude %d bins from structural decoding",
            sum((~mask).sum() for mask in structural_masks),
        )
    else:
        LOGGER.info("No accessory tracks supplied; skipping accessory overlay")
    preprocessor = FeaturePreprocessor.from_dict(
        document["core_tracks"], document["preprocessing"]
    )
    structural_model = CompartmentHSMM.from_dict(
        preprocessor.feature_names,
        document["initialization"],
        document["structural_hsmm"],
    )

    LOGGER.info("Decoding structural HSMM")
    tables = []
    for sequence, labels, mask in zip(sequences, accessory_labels, structural_masks):
        calls, _ = structural_model.decode(
            preprocessor.transform(sequence), observation_mask=mask
        )
        states = np.asarray(STATES, dtype=object)[calls]
        states[labels != ""] = labels[labels != ""]
        table = sequence.coordinates.copy()
        table.insert(0, "chromosome", sequence.chromosome)
        table["state"] = states
        tables.append(table)
    segments = merge_segments(pd.concat(tables, ignore_index=True))
    _write_bed9(output_path, segments, document["colors"])
    LOGGER.info(
        "Wrote %d segments to %s (%.1f s elapsed)",
        len(segments), output_path, time.perf_counter() - started,
    )
    return segments
