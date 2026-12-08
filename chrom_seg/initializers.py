"""Render editable training and prediction YAMLs from Jinja templates."""

from __future__ import annotations

from importlib.resources import files
import json
import os
from pathlib import Path
from typing import Any

from jinja2 import Environment, StrictUndefined
import yaml

from .pipeline import load_model


DEFAULT_CHROMOSOMES = ("Chr1", "Chr2", "Chr3", "Chr4", "Chr5")
DEFAULT_CORE_TRACKS = (
    {
        "name": "centromeric",
        "source": "centromeric",
        "normalization": {"strategy": "log1p", "scale": 0.001},
    },
    {
        "name": "transposable_elements",
        "source": "transposable_elements",
        "normalization": {"strategy": "log1p", "scale": 0.001},
    },
    {
        "name": "cg",
        "source": "cg",
        "normalization": {"strategy": "logit", "epsilon": 0.0001},
    },
    {
        "name": "chg",
        "source": "chg",
        "normalization": {"strategy": "logit", "epsilon": 0.0001},
    },
    {
        "name": "chh",
        "source": "chh",
        "normalization": {"strategy": "logit", "epsilon": 0.0001},
    },
)
DEFAULT_ACCESSORY_TRACKS = (
    {
        "name": "5S",
        "source": "5s_rdna",
        "normalization": {"strategy": "log1p", "scale": 0.001},
        "threshold": 0.5,
        "transition_width": 0.05,
        "min_duration_bins": 3,
        "mean_duration_bins": 10,
        "color": [33, 150, 243],
    },
    {
        "name": "45S",
        "source": "45s_rdna",
        "normalization": {"strategy": "log1p", "scale": 0.001},
        "threshold": 0.5,
        "transition_width": 0.05,
        "min_duration_bins": 3,
        "mean_duration_bins": 15,
        "color": [0, 188, 212],
    },
    {
        "name": "NUMT",
        "source": "mitochondria",
        "normalization": {"strategy": "log1p", "scale": 0.001},
        "threshold": 0.5,
        "transition_width": 0.05,
        "min_duration_bins": 1,
        "mean_duration_bins": 5,
        "color": [244, 67, 54],
    },
    {
        "name": "NUPT",
        "source": "plastid",
        "normalization": {"strategy": "log1p", "scale": 0.001},
        "threshold": 0.5,
        "transition_width": 0.05,
        "min_duration_bins": 1,
        "mean_duration_bins": 5,
        "color": [121, 85, 72],
    },
)
KNOWN_SOURCES = {
    track["name"]: track["source"]
    for track in DEFAULT_CORE_TRACKS + DEFAULT_ACCESSORY_TRACKS
}


def _template_text(kind: str, custom_template: str | Path | None) -> str:
    if custom_template is not None:
        return Path(custom_template).read_text()
    return files("chrom_seg").joinpath("templates", f"{kind}.yaml.j2").read_text()


def _environment() -> Environment:
    environment = Environment(
        undefined=StrictUndefined,
        autoescape=False,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters["yaml_scalar"] = lambda value: json.dumps(str(value))
    environment.filters["yaml_inline"] = lambda value: yaml.safe_dump(
        value, default_flow_style=True, sort_keys=False
    ).strip()
    return environment


def _data_reference(output_path: Path, data_directory: str | Path) -> str:
    directory = Path(data_directory).expanduser()
    if not directory.is_absolute():
        directory = Path.cwd() / directory
    relative = os.path.relpath(directory.resolve(), output_path.resolve().parent)
    return Path(relative).as_posix()


def _track_path(
    data_reference: str,
    filename_pattern: str,
    sample: str,
    logical_name: str,
    source_name: str,
) -> str:
    try:
        filename = filename_pattern.format(
            sample=sample, track=source_name, name=logical_name
        )
    except KeyError as error:
        raise ValueError(
            "filename pattern may use only {sample}, {track}, and {name}"
        ) from error
    return (Path(data_reference) / filename).as_posix()


def _write_rendered(
    kind: str,
    context: dict[str, Any],
    output_path: str | Path,
    custom_template: str | Path | None,
    force: bool,
) -> Path:
    output_path = Path(output_path)
    if output_path.exists() and not force:
        raise FileExistsError(
            f"{output_path} already exists; pass --force to overwrite it"
        )
    template = _environment().from_string(_template_text(kind, custom_template))
    rendered = template.render(**context)
    parsed = yaml.safe_load(rendered)
    if not isinstance(parsed, dict):
        raise ValueError("Rendered template must contain a top-level YAML mapping")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered)
    return output_path


def initialize_train_config(
    output_path: str | Path,
    samples: list[str],
    data_directory: str | Path = "data",
    chromosomes: list[str] | tuple[str, ...] = DEFAULT_CHROMOSOMES,
    bin_size: int = 10_000,
    filename_pattern: str = "{sample}.{track}.smoothed.bw",
    core_only: bool = False,
    template_path: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Render the built-in training template for one or more sample names."""

    samples = [str(sample).strip() for sample in samples]
    if not samples or any(not sample for sample in samples):
        raise ValueError("At least one non-empty sample name is required")
    if len(samples) != len(set(samples)):
        raise ValueError("Sample names must be unique")
    if bin_size <= 0:
        raise ValueError("bin_size must be positive")
    output = Path(output_path)
    data_reference = _data_reference(output, data_directory)
    core_tracks = [dict(track) for track in DEFAULT_CORE_TRACKS]
    accessory_tracks = [] if core_only else [dict(track) for track in DEFAULT_ACCESSORY_TRACKS]
    all_tracks = core_tracks + accessory_tracks
    sample_tracks = {
        sample: {
            track["name"]: _track_path(
                data_reference,
                filename_pattern,
                sample,
                track["name"],
                track["source"],
            )
            for track in all_tracks
        }
        for sample in samples
    }
    return _write_rendered(
        "train",
        {
            "bin_size": int(bin_size),
            "chromosomes": [str(chromosome) for chromosome in chromosomes],
            "samples": samples,
            "core_tracks": core_tracks,
            "accessory_tracks": accessory_tracks,
            "sample_tracks": sample_tracks,
            "data_directory": data_reference,
            "filename_pattern": filename_pattern,
        },
        output,
        template_path,
        force,
    )


def initialize_predict_config(
    output_path: str | Path,
    model_path: str | Path,
    sample: str,
    data_directory: str | Path = "data",
    chromosomes: list[str] | tuple[str, ...] = DEFAULT_CHROMOSOMES,
    filename_pattern: str = "{sample}.{track}.smoothed.bw",
    core_only: bool = False,
    template_path: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Render a prediction YAML containing the tracks required by a model."""

    sample = str(sample).strip()
    if not sample:
        raise ValueError("A non-empty sample name is required")
    model = load_model(model_path)
    core_tracks = list(model["core_tracks"])
    accessory_tracks = [] if core_only else list(model["accessory_tracks"])
    names = core_tracks + accessory_tracks
    output = Path(output_path)
    data_reference = _data_reference(output, data_directory)
    tracks = {
        name: _track_path(
            data_reference,
            filename_pattern,
            sample,
            name,
            KNOWN_SOURCES.get(name, name),
        )
        for name in names
    }
    return _write_rendered(
        "predict",
        {
            "sample": sample,
            "chromosomes": [str(chromosome) for chromosome in chromosomes],
            "core_tracks": core_tracks,
            "accessory_tracks": accessory_tracks,
            "tracks": tracks,
            "model_path": str(model_path),
            "data_directory": data_reference,
            "filename_pattern": filename_pattern,
        },
        output,
        template_path,
        force,
    )
