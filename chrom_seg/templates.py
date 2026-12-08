"""Rendering and interactive population of fixed initialization templates."""

from __future__ import annotations

from copy import deepcopy
from importlib.resources import files
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml
from jinja2 import Environment, StrictUndefined


TEMPLATE_NAMES = {"train": "train.yaml.j2", "predict": "predict.yaml.j2"}
DEFAULT_CHROMOSOMES = ["Chr1", "Chr2", "Chr3", "Chr4", "Chr5"]
DEFAULT_CORE_TRACKS = [
    {"name": "centromeric", "normalization": {"strategy": "log1p", "scale": 1e-3}},
    {"name": "transposable_elements", "normalization": {"strategy": "log1p", "scale": 1e-3}},
    {"name": "cg", "normalization": {"strategy": "logit", "epsilon": 1e-4}},
    {"name": "chg", "normalization": {"strategy": "logit", "epsilon": 1e-4}},
    {"name": "chh", "normalization": {"strategy": "logit", "epsilon": 1e-4}},
]
DEFAULT_ACCESSORY_TRACKS = {
    "5S": {
        "normalization": {"strategy": "log1p", "scale": 1e-3},
        "threshold": 0.5, "transition_width": 0.05,
        "min_duration_bins": 3, "max_duration_bins": 50,
        "mean_duration_bins": 10, "color": [33, 150, 243],
    },
    "45S": {
        "normalization": {"strategy": "log1p", "scale": 1e-3},
        "threshold": 0.5, "transition_width": 0.05,
        "min_duration_bins": 3, "max_duration_bins": 50,
        "mean_duration_bins": 15, "color": [0, 188, 212],
    },
    "NUMT": {
        "normalization": {"strategy": "log1p", "scale": 1e-3},
        "threshold": 0.5, "transition_width": 0.05,
        "min_duration_bins": 1, "max_duration_bins": 50,
        "mean_duration_bins": 5, "color": [244, 67, 54],
    },
    "NUPT": {
        "normalization": {"strategy": "log1p", "scale": 1e-3},
        "threshold": 0.5, "transition_width": 0.05,
        "min_duration_bins": 1, "max_duration_bins": 50,
        "mean_duration_bins": 5, "color": [121, 85, 72],
    },
}
LOGGER = logging.getLogger(__name__)


def _default_values(kind: str) -> dict[str, Any]:
    if kind == "train":
        return {
            "bin_size": 10_000,
            "chromosomes": DEFAULT_CHROMOSOMES,
            "core_tracks": DEFAULT_CORE_TRACKS,
            "accessory_tracks": [],
            "samples": [],
            "sample_track_patterns": {},
            "initialization": {
                "centromere_track": "centromeric",
                "pericentromere_tracks": ["transposable_elements", "chg", "chh"],
                "pericentromere_seed_quantile": 0.65,
            },
            "model": {
                "max_iterations": 20, "tolerance": 1e-3, "student_t_dofs": 4,
                "min_segment_bp": {
                    "ARM": 500_000, "PERI": 500_000, "CENT": 500_000,
                },
                "max_duration_bp": 1_000_000,
                "duration_mean_bp": 750_000, "transition_inertia": 0.995,
                "random_seed": 7,
                "allowed_start_states": ["ARM"], "allowed_end_states": ["ARM"],
            },
        }
    if kind == "predict":
        return {
            "model_path": "", "chromosomes": DEFAULT_CHROMOSOMES,
            "sample": "", "core_tracks": [], "accessory_tracks": [], "tracks": {},
        }
    raise ValueError(f"Unknown initializer {kind!r}")


def _deep_update(target: dict[str, Any], source: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in source.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = deepcopy(value)
    return target


def _set_dotted_value(context: dict[str, Any], assignment: str) -> None:
    if "=" not in assignment:
        raise ValueError(f"--set expects KEY=VALUE, got {assignment!r}")
    key, raw_value = assignment.split("=", 1)
    parts = [part for part in key.split(".") if part]
    if not parts:
        raise ValueError(f"--set has an empty key: {assignment!r}")
    try:
        value = yaml.safe_load(raw_value)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML value in --set {assignment!r}") from error
    target = context
    for part in parts[:-1]:
        existing = target.get(part)
        if existing is None:
            target[part] = {}
        elif not isinstance(existing, dict):
            raise ValueError(f"Cannot assign {assignment!r}: {part} is not a mapping")
        target = target[part]
    target[parts[-1]] = value


def build_init_values(
    kind: str,
    initial_values: Mapping[str, Any] | None = None,
    assignments: Sequence[str] = (),
) -> dict[str, Any]:
    """Combine packaged defaults, programmatic values, and ``--set`` overrides."""

    values = deepcopy(_default_values(kind))
    if initial_values is not None:
        _deep_update(values, initial_values)
    for assignment in assignments:
        _set_dotted_value(values, assignment)
    return values


def _prompt(message: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{message}{suffix}: ").strip()
    return value or default


def _names(value: str) -> list[str]:
    return [name.strip() for name in value.split(",") if name.strip()]


def _track_specification(name: str, accessory: bool) -> dict[str, Any]:
    if accessory:
        specification = deepcopy(DEFAULT_ACCESSORY_TRACKS.get(name, {}))
        specification.setdefault("normalization", {"strategy": "none"})
        specification.setdefault("threshold", 1.0)
        specification.setdefault("transition_width", 0.1)
        specification.setdefault("min_duration_bins", 1)
        specification.setdefault("max_duration_bins", 50)
        specification.setdefault("mean_duration_bins", 5)
        specification.setdefault("color", [128, 128, 128])
    else:
        specification = next(
            (deepcopy(item) for item in DEFAULT_CORE_TRACKS if item["name"] == name),
            {"name": name, "normalization": {"strategy": "none"}},
        )
    specification["name"] = name
    return specification


def prompt_train_values(values: dict[str, Any]) -> dict[str, Any]:
    """Interactively fill the values needed by the packaged train template."""

    values["bin_size"] = int(_prompt("Bin size (bp)", str(values["bin_size"])))
    values["chromosomes"] = _names(
        _prompt("Chromosomes (comma-separated)", ",".join(values["chromosomes"]))
    )
    current_core = ",".join(track["name"] for track in values["core_tracks"])
    core_names = _names(_prompt("Core track names (comma-separated)", current_core))
    values["core_tracks"] = [_track_specification(name, accessory=False) for name in core_names]
    centromere_default = values["initialization"]["centromere_track"]
    if centromere_default not in core_names and core_names:
        centromere_default = core_names[0]
    values["initialization"]["centromere_track"] = _prompt(
        "Core track used to seed CENT", centromere_default
    )
    peri_default = [
        name for name in values["initialization"]["pericentromere_tracks"]
        if name in core_names
    ]
    if not peri_default:
        peri_default = [
            name for name in core_names
            if name != values["initialization"]["centromere_track"]
        ]
    values["initialization"]["pericentromere_tracks"] = _names(
        _prompt("Core tracks used to seed PERI (comma-separated)", ",".join(peri_default))
    )
    current_accessory = ",".join(track["name"] for track in values["accessory_tracks"])
    accessory_names = _names(
        _prompt("Accessory track names (comma-separated; blank for none)", current_accessory)
    )
    values["accessory_tracks"] = [
        _track_specification(name, accessory=True) for name in accessory_names
    ]
    sample_names = _names(
        _prompt("Training sample names (comma-separated)", ",".join(values["samples"]))
    )
    values["samples"] = sample_names
    all_tracks = values["core_tracks"] + values["accessory_tracks"]
    patterns = values.setdefault("sample_track_patterns", {})
    for track in all_tracks:
        name = track["name"]
        default = str(patterns.get(name, f"data/{{sample_name}}.{name}.bw"))
        patterns[name] = _prompt(
            f"Path pattern for {name} (use {{sample_name}})", default
        )
    return values


def prompt_predict_values(values: dict[str, Any]) -> dict[str, Any]:
    """Interactively fill the sample and paths needed for prediction."""

    values["chromosomes"] = _names(
        _prompt("Chromosomes (comma-separated)", ",".join(values["chromosomes"]))
    )
    values["sample"] = _prompt("Sample name", str(values["sample"]))
    if values["accessory_tracks"]:
        include_accessory = _prompt("Include all accessory tracks? (yes/no)", "yes")
        if include_accessory.lower() not in {"y", "yes"}:
            values["accessory_tracks"] = []
    for name in values["core_tracks"] + values["accessory_tracks"]:
        default = str(values["tracks"].get(name, f"data/{values['sample']}.{name}.bw"))
        values["tracks"][name] = _prompt(f"Path for {name}", default)
    return values


def _yaml_dump(value: Any, flow_style: bool) -> str:
    rendered = yaml.safe_dump(
        value, default_flow_style=flow_style, allow_unicode=True,
        sort_keys=False, width=120,
    ).strip()
    return rendered.removesuffix("\n...")


def _environment() -> Environment:
    environment = Environment(
        undefined=StrictUndefined, keep_trailing_newline=True, autoescape=False,
    )
    environment.filters["yaml_scalar"] = lambda value: _yaml_dump(value, True)
    environment.filters["yaml_inline"] = lambda value: _yaml_dump(value, True)
    environment.filters["sample_path"] = (
        lambda pattern, sample: str(pattern).replace("{sample_name}", str(sample))
    )
    return environment


def _validate_values(kind: str, values: Mapping[str, Any]) -> None:
    if kind == "train":
        core_names = [track["name"] for track in values["core_tracks"]]
        if not core_names:
            raise ValueError("Provide at least one core track")
        initialization = values["initialization"]
        if initialization["centromere_track"] not in core_names:
            raise ValueError("CENT initialization track must be a core track")
        if (
            not initialization["pericentromere_tracks"]
            or any(name not in core_names for name in initialization["pericentromere_tracks"])
        ):
            raise ValueError("PERI initialization tracks must be core tracks")
        if not values["samples"]:
            raise ValueError("Provide training samples with --set samples=... or --prompt")
        names = core_names + [track["name"] for track in values["accessory_tracks"]]
        patterns = values["sample_track_patterns"]
        missing = [name for name in names if name not in patterns]
        if missing:
            raise ValueError("Missing track path patterns: " + ", ".join(missing))
        invalid = [
            name for name in names
            if "{sample_name}" not in str(patterns[name])
        ]
        if invalid:
            raise ValueError(
                "Track path patterns must include {sample_name}: " + ", ".join(invalid)
            )
    else:
        if not values["model_path"]:
            raise ValueError("init-predict requires --model")
        if not values["sample"]:
            raise ValueError("Provide a sample with --set sample=... or --prompt")
        expected = values["core_tracks"] + values["accessory_tracks"]
        missing = [name for name in expected if name not in values["tracks"]]
        if missing:
            raise ValueError("Missing prediction track paths: " + ", ".join(missing))


def render_init_template(
    kind: str,
    output_path: str | Path,
    values: Mapping[str, Any] | None = None,
    assignments: Sequence[str] = (),
) -> str:
    """Render the fixed package template after validating its populated values."""

    try:
        template_name = TEMPLATE_NAMES[kind]
    except KeyError as error:
        raise ValueError(f"Unknown initializer {kind!r}") from error
    context = build_init_values(kind, values, assignments)
    _validate_values(kind, context)
    template_text = files("chrom_seg").joinpath("templates", template_name).read_text()
    rendered = _environment().from_string(template_text).render(**context)
    try:
        parsed = yaml.safe_load(rendered)
    except yaml.YAMLError as error:
        raise ValueError(f"Rendered {kind} template is not valid YAML") from error
    if not isinstance(parsed, dict):
        raise ValueError("Rendered template must contain a top-level YAML mapping")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered)
    LOGGER.info("Wrote %s configuration template to %s", kind, output_path)
    return rendered
