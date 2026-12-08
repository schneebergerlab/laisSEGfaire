"""YAML configuration parsing and validation."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml


NORMALIZATION_STRATEGIES = {"none", "log1p", "logit"}
STRUCTURAL_STATES = ("ARM", "PERI", "CENT")


def load_yaml(path: str | Path) -> tuple[dict[str, Any], Path]:
    """Read a YAML mapping and return it with its containing directory."""

    path = Path(path)
    with path.open() as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: top-level YAML value must be a mapping")
    return value, path.resolve().parent


def _mapping(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be a mapping")
    return value


def parse_normalization(value: Any, location: str) -> dict[str, Any]:
    """Validate and canonicalize one nonlinear track transformation."""

    if isinstance(value, str):
        result: dict[str, Any] = {"strategy": value}
    else:
        result = deepcopy(_mapping(value, location))
    strategy = result.get("strategy")
    if strategy not in NORMALIZATION_STRATEGIES:
        choices = ", ".join(sorted(NORMALIZATION_STRATEGIES))
        raise ValueError(f"{location}.strategy must be one of: {choices}")
    if strategy == "log1p":
        scale = float(result.get("scale", 1.0))
        if scale <= 0:
            raise ValueError(f"{location}.scale must be positive")
        result = {"strategy": strategy, "scale": scale}
    elif strategy == "logit":
        epsilon = float(result.get("epsilon", 1e-4))
        if not 0 < epsilon < 0.5:
            raise ValueError(f"{location}.epsilon must be between 0 and 0.5")
        result = {"strategy": strategy, "epsilon": epsilon}
    else:
        result = {"strategy": strategy}
    return result


def parse_core_tracks(value: Any) -> dict[str, dict[str, Any]]:
    tracks = _mapping(value, "core_tracks")
    if not tracks:
        raise ValueError("core_tracks must contain at least one track")
    result = {}
    for name, specification in tracks.items():
        specification = _mapping(specification, f"core_tracks.{name}")
        if "normalization" not in specification:
            raise ValueError(f"core_tracks.{name}.normalization is required")
        result[str(name)] = {
            "normalization": parse_normalization(
                specification["normalization"],
                f"core_tracks.{name}.normalization",
            )
        }
    return result


def parse_structural_states(value: Any, location: str) -> list[str]:
    """Validate a non-empty structural-state list used at a chromosome boundary."""

    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{location} must be a non-empty list of structural states")
    states = [str(state) for state in value]
    invalid = sorted(set(states) - set(STRUCTURAL_STATES))
    if invalid:
        raise ValueError(
            f"{location} contains unknown state(s): " + ", ".join(invalid)
        )
    if len(set(states)) != len(states):
        raise ValueError(f"{location} must not contain duplicate states")
    return states


def parse_state_durations(value: Any, location: str) -> dict[str, int]:
    """Canonicalize a shared or state-specific structural duration setting."""

    if isinstance(value, Mapping):
        supplied = set(value)
        expected = set(STRUCTURAL_STATES)
        missing = sorted(expected - supplied)
        extra = sorted(supplied - expected)
        if missing or extra:
            details = []
            if missing:
                details.append("missing " + ", ".join(missing))
            if extra:
                details.append("unexpected " + ", ".join(extra))
            raise ValueError(f"{location} state mapping has " + "; ".join(details))
        result = {state: int(value[state]) for state in STRUCTURAL_STATES}
    else:
        duration = int(value)
        result = {state: duration for state in STRUCTURAL_STATES}
    if any(duration < 1 for duration in result.values()):
        raise ValueError(f"{location} values must be positive")
    return result


def parse_accessory_tracks(value: Any) -> dict[str, dict[str, Any]]:
    if value is None:
        return {}
    tracks = _mapping(value, "accessory_tracks")
    result = {}
    for name, specification in tracks.items():
        location = f"accessory_tracks.{name}"
        specification = _mapping(specification, location)
        if "normalization" not in specification:
            raise ValueError(f"{location}.normalization is required")
        if "threshold" not in specification:
            raise ValueError(f"{location}.threshold is required")
        threshold = float(specification["threshold"])
        default_width = max(abs(threshold) * 0.1, 1e-6)
        transition_width = float(specification.get("transition_width", default_width))
        min_duration = int(specification.get("min_duration_bins", 1))
        max_duration = int(specification.get("max_duration_bins", 50))
        mean_duration = float(specification.get("mean_duration_bins", 10.0))
        transition_probability = float(
            specification.get("transition_probability", 0.001)
        )
        if transition_width <= 0:
            raise ValueError(f"{location}.transition_width must be positive")
        if min_duration < 1:
            raise ValueError(f"{location}.min_duration_bins must be positive")
        if max_duration < min_duration:
            raise ValueError(
                f"{location}.max_duration_bins must be at least min_duration_bins"
            )
        if mean_duration <= 0:
            raise ValueError(f"{location}.mean_duration_bins must be positive")
        if not 0 < transition_probability < 1:
            raise ValueError(
                f"{location}.transition_probability must be between zero and one"
            )
        result[str(name)] = {
            "normalization": parse_normalization(
                specification["normalization"], f"{location}.normalization"
            ),
            "threshold": threshold,
            "transition_width": transition_width,
            "min_duration_bins": min_duration,
            "max_duration_bins": max_duration,
            "mean_duration_bins": mean_duration,
            "transition_probability": transition_probability,
        }
        if "color" in specification:
            result[str(name)]["color"] = parse_color(
                specification["color"], f"{location}.color"
            )
    return result


def parse_color(value: Any, location: str) -> str:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        channels = [int(channel) for channel in value]
    elif isinstance(value, str):
        try:
            channels = [int(channel) for channel in value.split(",")]
        except ValueError as error:
            raise ValueError(f"{location} must be an RGB triplet") from error
    else:
        raise ValueError(f"{location} must be an RGB triplet")
    if len(channels) != 3 or any(channel < 0 or channel > 255 for channel in channels):
        raise ValueError(f"{location} channels must be between 0 and 255")
    return ",".join(str(channel) for channel in channels)


def _resolve_tracks(
    tracks: Any, base_directory: Path, location: str
) -> dict[str, str]:
    result = {}
    for name, value in _mapping(tracks, location).items():
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = base_directory / path
        result[str(name)] = str(path.resolve())
    return result


def parse_train_config(
    value: Mapping[str, Any], base_directory: Path
) -> dict[str, Any]:
    core = parse_core_tracks(value.get("core_tracks"))
    accessory = parse_accessory_tracks(value.get("accessory_tracks"))
    samples_value = value.get("samples")
    if not isinstance(samples_value, list) or not samples_value:
        raise ValueError("samples must be a non-empty list")
    expected = set(core) | set(accessory)
    samples = []
    names = set()
    for index, item in enumerate(samples_value):
        location = f"samples[{index}]"
        item = _mapping(item, location)
        name = str(item.get("name", "")).strip()
        if not name:
            raise ValueError(f"{location}.name is required")
        if name in names:
            raise ValueError(f"Duplicate sample name: {name}")
        names.add(name)
        tracks = _resolve_tracks(item.get("tracks"), base_directory, f"{location}.tracks")
        if set(tracks) != expected:
            missing = sorted(expected - set(tracks))
            extra = sorted(set(tracks) - expected)
            details = []
            if missing:
                details.append("missing " + ", ".join(missing))
            if extra:
                details.append("unexpected " + ", ".join(extra))
            raise ValueError(f"{name} track mismatch: {'; '.join(details)}")
        samples.append({"name": name, "tracks": tracks})

    bin_size = int(value.get("bin_size", 10_000))
    if bin_size <= 0:
        raise ValueError("bin_size must be positive")
    model = deepcopy(_mapping(value.get("model", {}), "model"))
    model.setdefault("max_iterations", 20)
    model.setdefault("tolerance", 1e-3)
    model.setdefault("student_t_dofs", 4)
    model.setdefault("min_segment_bp", {state: 500_000 for state in STRUCTURAL_STATES})
    model.setdefault("max_duration_bp", 1_000_000)
    model.setdefault("duration_mean_bp", 750_000)
    model.setdefault("transition_inertia", 0.995)
    model.setdefault("random_seed", 7)
    model.setdefault("allowed_start_states", ["ARM"])
    model.setdefault("allowed_end_states", ["ARM"])
    model["max_iterations"] = int(model["max_iterations"])
    model["tolerance"] = float(model["tolerance"])
    model["student_t_dofs"] = int(model["student_t_dofs"])
    model["min_segment_bp"] = parse_state_durations(
        model["min_segment_bp"], "model.min_segment_bp"
    )
    model["max_duration_bp"] = int(model["max_duration_bp"])
    model["duration_mean_bp"] = float(model["duration_mean_bp"])
    model["transition_inertia"] = float(model["transition_inertia"])
    model["random_seed"] = int(model["random_seed"])
    model["allowed_start_states"] = parse_structural_states(
        model["allowed_start_states"], "model.allowed_start_states"
    )
    model["allowed_end_states"] = parse_structural_states(
        model["allowed_end_states"], "model.allowed_end_states"
    )
    if model["max_iterations"] < 1:
        raise ValueError("model.max_iterations must be positive")
    if model["max_duration_bp"] < max(model["min_segment_bp"].values()):
        raise ValueError("model.max_duration_bp must be at least every min_segment_bp")

    initialization = deepcopy(
        _mapping(value.get("initialization", {}), "initialization")
    )
    initialization.setdefault("centromere_track", "centromeric")
    initialization.setdefault(
        "pericentromere_tracks", [
            name for name in ("transposable_elements", "chg", "chh") if name in core
        ]
    )
    initialization.setdefault("pericentromere_seed_quantile", 0.65)
    centromere_track = str(initialization["centromere_track"])
    pericentromere_tracks = [str(name) for name in initialization["pericentromere_tracks"]]
    pericentromere_seed_quantile = float(initialization["pericentromere_seed_quantile"])
    if centromere_track not in core:
        raise ValueError("initialization.centromere_track must name a core track")
    if not pericentromere_tracks or any(name not in core for name in pericentromere_tracks):
        raise ValueError(
            "initialization.pericentromere_tracks must contain core track names"
        )
    if not 0 < pericentromere_seed_quantile < 1:
        raise ValueError(
            "initialization.pericentromere_seed_quantile must be between zero and one"
        )

    colors = {"ARM": "76,175,80", "PERI": "255,152,0", "CENT": "156,39,176"}
    default_accessory_colors = [
        "33,150,243", "0,188,212", "244,67,54", "121,85,72",
        "233,30,99", "63,81,181", "0,150,136", "255,193,7",
    ]
    for index, (name, specification) in enumerate(accessory.items()):
        colors[name] = specification.get(
            "color", default_accessory_colors[index % len(default_accessory_colors)]
        )
    for name, color in _mapping(value.get("colors", {}), "colors").items():
        colors[str(name)] = parse_color(color, f"colors.{name}")

    chromosomes = value.get("chromosomes")
    if chromosomes is not None:
        if not isinstance(chromosomes, list) or not chromosomes:
            raise ValueError("chromosomes must be a non-empty list when provided")
        chromosomes = [str(chromosome) for chromosome in chromosomes]
    return {
        "bin_size": bin_size,
        "chromosomes": chromosomes,
        "core_tracks": core,
        "accessory_tracks": accessory,
        "samples": samples,
        "model": model,
        "initialization": {
            "centromere_track": centromere_track,
            "pericentromere_tracks": pericentromere_tracks,
            "pericentromere_seed_quantile": pericentromere_seed_quantile,
        },
        "colors": colors,
    }


def parse_predict_config(
    value: Mapping[str, Any],
    base_directory: Path,
    core_track_names: list[str],
    accessory_track_names: list[str],
) -> dict[str, Any]:
    sample = _mapping(value.get("sample"), "sample")
    name = str(sample.get("name", "")).strip()
    if not name:
        raise ValueError("sample.name is required")
    tracks = _resolve_tracks(sample.get("tracks"), base_directory, "sample.tracks")
    supplied = set(tracks)
    core = set(core_track_names)
    accessory = set(accessory_track_names)
    if not core.issubset(supplied):
        raise ValueError(
            "Missing core tracks: " + ", ".join(sorted(core - supplied))
        )
    supplied_accessory = supplied - core
    if supplied_accessory and supplied_accessory != accessory:
        missing = accessory - supplied_accessory
        extra = supplied_accessory - accessory
        details = []
        if missing:
            details.append("missing " + ", ".join(sorted(missing)))
        if extra:
            details.append("unexpected " + ", ".join(sorted(extra)))
        raise ValueError("Accessory tracks must be all present or all absent: " + "; ".join(details))
    chromosomes = value.get("chromosomes")
    if chromosomes is not None:
        if not isinstance(chromosomes, list) or not chromosomes:
            raise ValueError("chromosomes must be a non-empty list when provided")
        chromosomes = [str(chromosome) for chromosome in chromosomes]
    return {"name": name, "tracks": tracks, "chromosomes": chromosomes}
