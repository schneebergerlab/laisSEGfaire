import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig
import pytest
import yaml
from pomegranate.distributions import StudentT

from chrom_seg.accessory import AccessoryTrackHSMM
from chrom_seg.cli import build_parser
from chrom_seg.config import parse_train_config
from chrom_seg.features import FeaturePreprocessor
from chrom_seg.hsmm import DenseHSMM
from chrom_seg.io import BinnedSequence
from chrom_seg.model import CompartmentHSMM, STATES
from chrom_seg.pipeline import MODEL_FORMAT, load_model, merge_segments, predict, train_model
from chrom_seg.pipeline import configure_torch_threads
from chrom_seg.templates import (
    build_init_values,
    prompt_predict_values,
    prompt_train_values,
    render_init_template,
)


CORE_SPECS = {
    "centromeric": {"normalization": {"strategy": "log1p", "scale": 1e-3}},
    "transposable_elements": {"normalization": {"strategy": "log1p", "scale": 1e-3}},
    "cg": {"normalization": {"strategy": "logit", "epsilon": 1e-4}},
    "chg": {"normalization": {"strategy": "logit", "epsilon": 1e-4}},
    "chh": {"normalization": {"strategy": "logit", "epsilon": 1e-4}},
}


def _sequence(n=60, accessory=False):
    index = np.arange(n)
    centromeric = np.full(n, 0.01)
    transposons = np.full(n, 0.05)
    methylation = np.full(n, 0.2)
    transposons[n // 3 : 2 * n // 3] = 0.8
    methylation[n // 3 : 2 * n // 3] = 0.7
    centromeric[n // 2 - 3 : n // 2 + 3] = 1.0
    frame = pd.DataFrame(
        {
            "start": index * 100,
            "end": (index + 1) * 100,
            "centromeric": centromeric,
            "transposable_elements": transposons,
            "cg": np.clip(methylation + 0.1, 0, 1),
            "chg": methylation,
            "chh": methylation,
        }
    )
    if accessory:
        values = np.zeros(n)
        values[5:15] = 1.0
        values[10] = 0.49
        frame["5S"] = values
    return BinnedSequence("test", "Chr1", n * 100, frame)


def test_preprocessor_returns_float32_and_round_trips():
    sequence = _sequence()
    preprocessor = FeaturePreprocessor(CORE_SPECS)
    transformed = preprocessor.fit_transform([sequence])[0]
    restored = FeaturePreprocessor.from_dict(CORE_SPECS, preprocessor.to_dict())
    assert transformed.shape == (60, 5)
    assert transformed.dtype == np.float32
    assert np.isfinite(transformed).all()
    assert np.allclose(transformed, restored.transform(sequence))


def test_cli_and_model_format_use_laissegfaire_branding():
    assert build_parser().prog == "lsf"
    assert MODEL_FORMAT == "laisSEGfaire-two-step"


def test_merge_segments_only_merges_adjacent_equal_states():
    frame = pd.DataFrame(
        {
            "chromosome": ["Chr1"] * 5,
            "start": [0, 10, 20, 30, 40],
            "end": [10, 20, 30, 40, 50],
            "state": ["ARM", "ARM", "CENT", "ARM", "ARM"],
        }
    )
    segments = merge_segments(frame)
    assert segments[["start", "end", "state"]].values.tolist() == [
        [0, 20, "ARM"],
        [20, 30, "CENT"],
        [30, 50, "ARM"],
    ]


def test_merge_segments_omits_empty_structural_spans_after_overlay():
    # A structural PERI run is completely replaced by an accessory label. An
    # empty PERI BED interval must not survive the subsequent merge.
    frame = pd.DataFrame(
        {
            "chromosome": ["Chr1"] * 4,
            "start": [0, 10, 20, 20],
            "end": [10, 20, 20, 30],
            "state": ["ARM", "5S", "PERI", "ARM"],
        }
    )
    segments = merge_segments(frame)
    assert (segments["end"] > segments["start"]).all()
    assert "PERI" not in set(segments["state"])


def test_accessory_hsmm_can_bridge_a_subthreshold_dip_without_raw_gate():
    specification = {
        "normalization": {"strategy": "none"},
        "threshold": 0.5,
        "transition_width": 0.05,
        "min_duration_bins": 2,
        "max_duration_bins": 30,
        "mean_duration_bins": 10.0,
        "transition_probability": 0.01,
    }
    sequence = _sequence(accessory=True)
    calls, posterior = AccessoryTrackHSMM("5S", specification).predict(sequence)
    assert calls[10]
    assert sequence.bins.loc[10, "5S"] < specification["threshold"]
    assert calls[6:9].all()
    assert np.isfinite(posterior).all()


def test_structural_hsmm_serialization_preserves_predictions():
    sequences = [_sequence(), _sequence()]
    preprocessor = FeaturePreprocessor(CORE_SPECS)
    X = preprocessor.fit_transform(sequences)
    initialization = {
        "centromere_track": "centromeric",
        "pericentromere_tracks": ["transposable_elements", "chg", "chh"],
    }
    model = CompartmentHSMM(
        tuple(CORE_SPECS),
        initialization,
        max_iter=1,
        min_durations=(2, 2, 2),
        max_duration=20,
        duration_means=(10, 10, 10),
    ).fit(X)
    restored = CompartmentHSMM.from_dict(
        tuple(CORE_SPECS), initialization, model.to_dict()
    )
    calls, posterior = model.decode(X[0])
    restored_calls, restored_posterior = restored.decode(X[0])
    assert np.array_equal(calls, restored_calls)
    assert np.allclose(posterior, restored_posterior, atol=1e-5)
    assert set(calls).issubset(range(len(STATES)))


def test_structural_hsmm_defaults_to_arm_boundary_priors_and_round_trips():
    sequences = [_sequence(), _sequence()]
    preprocessor = FeaturePreprocessor(CORE_SPECS)
    X = preprocessor.fit_transform(sequences)
    initialization = {
        "centromere_track": "centromeric",
        "pericentromere_tracks": ["transposable_elements", "chg", "chh"],
    }
    model = CompartmentHSMM(
        tuple(CORE_SPECS), initialization, max_iter=1,
        min_durations=(2, 2, 2), max_duration=20,
        duration_means=(10, 10, 10),
    ).fit(X)
    parameters = model.to_dict()
    assert parameters["allowed_start_states"] == ["ARM"]
    assert parameters["allowed_end_states"] == ["ARM"]
    expected_boundary = np.asarray([1.0, 1e-3, 1e-3])
    expected_boundary /= expected_boundary.sum()
    assert np.allclose(parameters["starts"], expected_boundary)
    assert np.allclose(parameters["ends"], expected_boundary)
    restored = CompartmentHSMM.from_dict(tuple(CORE_SPECS), initialization, parameters)
    assert restored.allowed_start_states == ("ARM",)
    assert restored.allowed_end_states == ("ARM",)


def test_training_config_defaults_and_validates_boundary_states(tmp_path):
    config = {
        "core_tracks": {
            "centromeric": {"normalization": "none"},
            "peri": {"normalization": "none"},
        },
        "samples": [{"name": "one", "tracks": {"centromeric": "a.bw", "peri": "b.bw"}}],
        "initialization": {"centromere_track": "centromeric", "pericentromere_tracks": ["peri"]},
    }
    parsed = parse_train_config(config, tmp_path)
    assert parsed["model"]["allowed_start_states"] == ["ARM"]
    assert parsed["model"]["allowed_end_states"] == ["ARM"]
    assert parsed["model"]["min_segment_bp"] == {
        "ARM": 500_000, "PERI": 500_000, "CENT": 500_000,
    }
    assert parsed["initialization"]["pericentromere_seed_quantile"] == 0.65
    config["initialization"]["pericentromere_seed_quantile"] = 0.80
    parsed = parse_train_config(config, tmp_path)
    assert parsed["initialization"]["pericentromere_seed_quantile"] == 0.80
    config["model"] = {"allowed_start_states": ["PERI", "CENT"], "allowed_end_states": ["CENT"]}
    config["model"]["min_segment_bp"] = {"ARM": 200_000, "PERI": 500_000, "CENT": 500_000}
    parsed = parse_train_config(config, tmp_path)
    assert parsed["model"]["allowed_start_states"] == ["PERI", "CENT"]
    assert parsed["model"]["allowed_end_states"] == ["CENT"]
    assert parsed["model"]["min_segment_bp"] == {
        "ARM": 200_000, "PERI": 500_000, "CENT": 500_000,
    }
    config["model"]["allowed_end_states"] = ["TELOMERE"]
    with pytest.raises(ValueError, match="model.allowed_end_states contains unknown"):
        parse_train_config(config, tmp_path)
    config["model"]["allowed_end_states"] = ["CENT"]
    config["initialization"]["pericentromere_seed_quantile"] = 1.0
    with pytest.raises(ValueError, match="pericentromere_seed_quantile"):
        parse_train_config(config, tmp_path)
    config["initialization"]["pericentromere_seed_quantile"] = 0.80
    config["model"]["min_segment_bp"] = {"ARM": 200_000, "PERI": 500_000}
    with pytest.raises(ValueError, match="model.min_segment_bp state mapping has missing CENT"):
        parse_train_config(config, tmp_path)


def test_dense_hsmm_uses_pomegranate_emissions_and_durations(caplog):
    rng = np.random.default_rng(9)
    X = rng.normal(size=(1, 18, 2)).astype(np.float32)
    emissions = [
        StudentT(
            4,
            means=np.zeros(2, dtype=np.float32),
            covs=np.ones(2, dtype=np.float32),
            covariance_type="diag",
        )
        for _ in range(2)
    ]
    hsmm = DenseHSMM(
        distributions=emissions,
        edges=np.array([[0.98, 0.02], [0.02, 0.98]], dtype=np.float32),
        starts=np.array([0.5, 0.5], dtype=np.float32),
        ends=np.ones(2, dtype=np.float32),
        duration_probs=np.array([[0.0, 0.7, 0.3], [0.0, 0.7, 0.3]], dtype=np.float32),
        min_duration=2,
        max_iter=1,
    )
    posterior = hsmm.predict_proba(X)
    assert posterior.shape == (1, 18, 2)
    assert np.allclose(posterior.detach().numpy().sum(axis=2), 1.0, atol=1e-4)
    path = hsmm.viterbi(X)[0].detach().numpy()
    run_starts = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1]
    run_ends = np.r_[run_starts[1:], len(path)]
    assert np.all(run_ends - run_starts >= 2)
    with caplog.at_level(logging.INFO, logger="chrom_seg.hsmm"):
        hsmm.fit(X)
    assert "HSMM iteration 1/1" in caplog.text


def _write_bigwig(path: Path, values: np.ndarray, bin_size=100):
    length = len(values) * bin_size
    starts = (np.arange(len(values)) * bin_size).tolist()
    ends = (np.arange(1, len(values) + 1) * bin_size).tolist()
    handle = pyBigWig.open(str(path), "w")
    handle.addHeader([("Chr1", length)])
    handle.addEntries(["Chr1"] * len(values), starts, ends=ends, values=values.tolist())
    handle.close()


def test_train_predict_round_trip_writes_only_json_then_bed9(tmp_path):
    sequence = _sequence(accessory=True)
    tracks = list(CORE_SPECS) + ["5S"]
    sample_tracks = {}
    for track in tracks:
        path = tmp_path / f"train.{track}.bw"
        _write_bigwig(path, sequence.bins[track].to_numpy(dtype=float))
        sample_tracks[track] = path.name

    train_config = {
        "bin_size": 100,
        "chromosomes": ["Chr1"],
        "core_tracks": CORE_SPECS,
        "accessory_tracks": {
            "5S": {
                "normalization": "none",
                "threshold": 0.5,
                "transition_width": 0.05,
                "min_duration_bins": 2,
                "max_duration_bins": 30,
                "mean_duration_bins": 10,
            }
        },
        "samples": [{"name": "train", "tracks": sample_tracks}],
        "initialization": {
            "centromere_track": "centromeric",
            "pericentromere_tracks": ["transposable_elements", "chg", "chh"],
        },
        "model": {
            "max_iterations": 1,
            "min_segment_bp": {"ARM": 200, "PERI": 200, "CENT": 300},
            "max_duration_bp": 2000,
            "duration_mean_bp": 1000,
        },
    }
    train_path = tmp_path / "train.yaml"
    train_path.write_text(yaml.safe_dump(train_config, sort_keys=False))
    model_path = tmp_path / "model.json"
    train_model(train_path, model_path)
    assert [path.name for path in tmp_path.glob("*.json")] == ["model.json"]
    document = load_model(model_path)
    assert document["format"] == MODEL_FORMAT
    assert document["states"] == list(STATES)
    assert "duration_probabilities" in document["structural_hsmm"]
    assert document["structural_hsmm"]["min_durations"] == [2, 2, 3]

    predict_path = tmp_path / "predict.yaml"
    predict_path.write_text(
        yaml.safe_dump(
            {
                "sample": {"name": "prediction", "tracks": sample_tracks},
                "chromosomes": ["Chr1"],
            },
            sort_keys=False,
        )
    )
    bed_path = tmp_path / "prediction.bed"
    predict(predict_path, model_path, bed_path)
    bed = pd.read_csv(bed_path, sep="\t", header=None)
    assert bed.shape[1] == 9
    assert set(bed[3]).issubset(set(STATES) | {"5S"})
    assert set(bed[8]).issubset(set(document["colors"].values()))

    core_only = {name: sample_tracks[name] for name in CORE_SPECS}
    predict_path.write_text(
        yaml.safe_dump(
            {
                "sample": {"name": "prediction", "tracks": core_only},
                "chromosomes": ["Chr1"],
            },
            sort_keys=False,
        )
    )
    predict(predict_path, model_path, bed_path)
    core_bed = pd.read_csv(bed_path, sep="\t", header=None)
    assert set(core_bed[3]).issubset(set(STATES))


def test_training_config_rejects_mismatched_sample_tracks(tmp_path):
    config = {
        "core_tracks": {
            "a": {"normalization": "none"},
            "b": {"normalization": "none"},
        },
        "samples": [
            {"name": "one", "tracks": {"a": "a.bw", "b": "b.bw"}},
            {"name": "two", "tracks": {"a": "a.bw"}},
        ],
        "initialization": {
            "centromere_track": "a",
            "pericentromere_tracks": ["b"],
        },
    }
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    try:
        train_model(path, tmp_path / "model.json")
    except ValueError as error:
        assert "two track mismatch" in str(error)
    else:
        raise AssertionError("mismatched sample tracks were accepted")


def _train_template_context():
    core_tracks = [
        {"name": name, "normalization": specification["normalization"]}
        for name, specification in CORE_SPECS.items()
    ]
    return {
        "bin_size": 10_000,
        "chromosomes": ["Chr1"],
        "core_tracks": core_tracks,
        "accessory_tracks": [],
        "samples": ["col0", "tah0"],
        "sample_track_patterns": {
            name: f"data/{{sample_name}}.{name}.bw" for name in CORE_SPECS
        },
    }


def test_packaged_train_initializer_renders_context_and_set_overrides(tmp_path):
    output = tmp_path / "rendered.yaml"
    render_init_template(
        "train",
        output,
        values=_train_template_context(),
        assignments=["bin_size=5000"],
    )
    rendered = yaml.safe_load(output.read_text())
    assert rendered["bin_size"] == 5000
    assert rendered["samples"][0]["name"] == "col0"
    assert rendered["samples"][1]["tracks"]["centromeric"] == "data/tah0.centromeric.bw"
    assert set(rendered["samples"][0]["tracks"]) == set(CORE_SPECS)


def test_dotted_set_accepts_sample_name_path_patterns():
    values = build_init_values(
        "train",
        assignments=[
            "samples=[col0]",
            "sample_track_patterns.centromeric=data/{sample_name}.centromeric.bw",
        ],
    )
    assert values["samples"] == ["col0"]
    assert (
        values["sample_track_patterns"]["centromeric"]
        == "data/{sample_name}.centromeric.bw"
    )


def test_packaged_initializer_requires_train_samples(tmp_path):
    with pytest.raises(ValueError, match="Provide training samples"):
        render_init_template("train", tmp_path / "rendered.yaml")


def test_packaged_predict_template_renders_to_prediction_yaml(tmp_path):
    train_output = tmp_path / "train.yaml"
    predict_output = tmp_path / "predict.yaml"
    render_init_template(
        "train",
        train_output,
        values=_train_template_context(),
    )
    predict_context = {
        "model_path": "model.json",
        "chromosomes": ["Chr1"],
        "sample": "col0",
        "core_tracks": list(CORE_SPECS),
        "accessory_tracks": [],
        "tracks": {name: f"data/col0.{name}.bw" for name in CORE_SPECS},
    }
    render_init_template(
        "predict",
        predict_output,
        values=predict_context,
    )
    train = yaml.safe_load(train_output.read_text())
    prediction = yaml.safe_load(predict_output.read_text())
    assert len(train["samples"]) == 2
    assert set(train["samples"][0]["tracks"]) == {
        "centromeric", "transposable_elements", "cg", "chg", "chh",
    }
    assert prediction["sample"]["name"] == "col0"


def test_init_subcommands_do_not_accept_a_template_option():
    parser = build_parser()
    args = parser.parse_args(["init-train", "--output", "train.yaml"])
    assert args.command == "init-train"
    assert not hasattr(args, "template")
    assert not hasattr(args, "context")


def test_torch_thread_configuration_and_cli_option(monkeypatch):
    calls = []
    monkeypatch.setattr("torch.set_num_threads", calls.append)
    configure_torch_threads(3)
    assert calls == [3]
    with pytest.raises(ValueError, match="positive"):
        configure_torch_threads(0)
    args = build_parser().parse_args(
        [
            "train", "--config", "train.yaml", "--output", "model.json",
            "--threads", "3", "--log-level", "DEBUG",
        ]
    )
    assert args.torch_threads == 3
    assert args.log_level == "DEBUG"


def test_prompted_train_values_collect_sample_paths(monkeypatch):
    answers = iter([
        "", "", "", "", "", "", "col0",
        "data/{sample_name}.cent.bw", "data/{sample_name}.te.bw",
        "data/{sample_name}.cg.bw", "data/{sample_name}.chg.bw",
        "data/{sample_name}.chh.bw",
    ])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    values = prompt_train_values(build_init_values("train"))
    assert values["samples"] == ["col0"]
    assert values["sample_track_patterns"]["centromeric"] == "data/{sample_name}.cent.bw"
    assert values["initialization"]["centromere_track"] == "centromeric"


def test_prompted_predict_can_skip_accessory_tracks(monkeypatch):
    answers = iter(["", "col0", "no", "cent.bw", "te.bw", "cg.bw", "chg.bw", "chh.bw"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    values = build_init_values(
        "predict",
        {
            "model_path": "model.json",
            "core_tracks": list(CORE_SPECS),
            "accessory_tracks": ["5S"],
        },
    )
    values = prompt_predict_values(values)
    assert values["accessory_tracks"] == []
    assert values["tracks"]["centromeric"] == "cent.bw"
