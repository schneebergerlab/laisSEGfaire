"""Configured feature transformations and robust standardisation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .io import BinnedSequence


def transform_values(values: np.ndarray, specification: Mapping[str, Any]) -> np.ndarray:
    """Apply one monotonic transformation without fitted parameters."""

    values = np.asarray(values, dtype=float)
    strategy = specification["strategy"]
    if strategy == "none":
        return values.copy()
    if strategy == "log1p":
        scale = float(specification["scale"])
        return np.log1p(np.maximum(values, 0.0) / scale)
    if strategy == "logit":
        epsilon = float(specification["epsilon"])
        clipped = np.clip(values, epsilon, 1.0 - epsilon)
        return np.log(clipped / (1.0 - clipped))
    raise ValueError(f"Unknown normalization strategy: {strategy}")


@dataclass
class FeaturePreprocessor:
    """Transform named core tracks and robustly scale them across samples."""

    track_specs: dict[str, dict[str, Any]]
    center: np.ndarray | None = None
    scale: np.ndarray | None = None

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(self.track_specs)

    def _raw_matrix(self, sequence: BinnedSequence) -> np.ndarray:
        columns = []
        for name, track in self.track_specs.items():
            values = sequence.bins[name].to_numpy(dtype=float, copy=True)
            columns.append(transform_values(values, track["normalization"]))
        return np.column_stack(columns)

    def fit(
        self,
        sequences: list[BinnedSequence],
        observation_masks: list[np.ndarray] | None = None,
    ) -> "FeaturePreprocessor":
        if not sequences:
            raise ValueError("At least one sequence is required")
        matrix = np.concatenate([self._raw_matrix(sequence) for sequence in sequences])
        retained = np.isfinite(matrix).all(axis=1)
        if observation_masks is not None:
            if len(observation_masks) != len(sequences):
                raise ValueError("observation_masks must align with sequences")
            mask = np.concatenate([np.asarray(item, dtype=bool) for item in observation_masks])
            if len(mask) != len(matrix):
                raise ValueError("observation_masks must align with sequence lengths")
            retained &= mask
        if not retained.any():
            raise ValueError("No complete, unmasked feature rows are available")
        fitted = matrix[retained]
        self.center = np.median(fitted, axis=0)
        lower, upper = np.quantile(fitted, [0.25, 0.75], axis=0)
        self.scale = upper - lower
        self.scale = np.where(self.scale > 1e-12, self.scale, 1.0)
        return self

    def transform(self, sequence: BinnedSequence) -> np.ndarray:
        if self.center is None or self.scale is None:
            raise RuntimeError("FeaturePreprocessor must be fitted first")
        matrix = self._raw_matrix(sequence)
        matrix = np.where(np.isfinite(matrix), matrix, self.center)
        return ((matrix - self.center) / self.scale).astype(np.float32)

    def fit_transform(
        self,
        sequences: list[BinnedSequence],
        observation_masks: list[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        self.fit(sequences, observation_masks=observation_masks)
        return [self.transform(sequence) for sequence in sequences]

    def to_dict(self) -> dict[str, Any]:
        if self.center is None or self.scale is None:
            raise RuntimeError("FeaturePreprocessor must be fitted first")
        return {
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
        }

    @classmethod
    def from_dict(
        cls,
        track_specs: dict[str, dict[str, Any]],
        parameters: Mapping[str, Any],
    ) -> "FeaturePreprocessor":
        center = np.asarray(parameters["center"], dtype=float)
        scale = np.asarray(parameters["scale"], dtype=float)
        if center.shape != (len(track_specs),) or scale.shape != center.shape:
            raise ValueError("Preprocessing parameters do not match core tracks")
        if not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Invalid preprocessing center or scale")
        return cls(track_specs=track_specs, center=center, scale=scale)
