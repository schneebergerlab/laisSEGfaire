"""The shared three-state ARM/PERI/CENT HSMM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import torch
from pomegranate.distributions import StudentT

from .hsmm import DenseHSMM


STATES = ("ARM", "PERI", "CENT")
BOUNDARY_DISALLOWED_WEIGHT = 1e-3


def _initial_transitions() -> np.ndarray:
    return np.asarray(
        [
            [0.9999, 0.00009, 0.00001],
            [0.00005, 0.9999, 0.00005],
            [0.00001, 0.00009, 0.9999],
        ],
        dtype=np.float32,
    )


def _boundary_probabilities(allowed_states: tuple[str, ...]) -> np.ndarray:
    """Return a strong, but non-zero, boundary prior for structural states."""

    allowed = set(allowed_states)
    invalid = sorted(allowed - set(STATES))
    if invalid:
        raise ValueError("Unknown structural boundary state(s): " + ", ".join(invalid))
    if not allowed:
        raise ValueError("At least one structural boundary state must be allowed")
    weights = np.asarray(
        [1.0 if state in allowed else BOUNDARY_DISALLOWED_WEIGHT for state in STATES],
        dtype=np.float32,
    )
    return weights / weights.sum()


def _seed_parameters(
    sequences: list[np.ndarray],
    feature_names: tuple[str, ...],
    initialization: Mapping[str, Any],
    observation_masks: list[np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.concatenate(sequences)
    if observation_masks is not None:
        mask = np.concatenate([np.asarray(item, dtype=bool) for item in observation_masks])
        matrix = matrix[mask]
    if len(matrix) == 0:
        raise ValueError("No unmasked observations are available to initialize the HSMM")

    centromere = matrix[:, feature_names.index(initialization["centromere_track"])]
    peri_indices = [
        feature_names.index(name) for name in initialization["pericentromere_tracks"]
    ]
    pericentromere = matrix[:, peri_indices].mean(axis=1)
    arm = (
        (centromere <= np.quantile(centromere, 0.35))
        & (pericentromere <= np.quantile(pericentromere, 0.45))
    )
    peri_seed_quantile = float(initialization.get("pericentromere_seed_quantile", 0.65))
    if not 0 < peri_seed_quantile < 1:
        raise ValueError("pericentromere_seed_quantile must be between zero and one")
    peri = (
        (centromere < np.quantile(centromere, 0.99))
        & (pericentromere >= np.quantile(pericentromere, peri_seed_quantile))
    )
    cent = centromere >= np.quantile(centromere, 0.99)
    masks = [arm, peri, cent]
    scores = [-centromere - pericentromere, pericentromere, centromere]
    fallback_quantiles = [0.50, 0.75, 0.90]
    global_variance = np.nanvar(matrix, axis=0) + 0.05
    minimum = max(20, matrix.shape[1] * 3)
    means, variances = [], []
    for mask, score, quantile in zip(masks, scores, fallback_quantiles):
        if mask.sum() < minimum:
            mask = score >= np.quantile(score, quantile)
        means.append(np.nanmean(matrix[mask], axis=0))
        variances.append(
            np.maximum(np.nanvar(matrix[mask], axis=0), global_variance * 0.10)
        )
    return np.asarray(means, dtype=np.float32), np.asarray(variances, dtype=np.float32)


@dataclass
class CompartmentHSMM:
    """Student-t HSMM shared across all training samples and chromosomes."""

    feature_names: tuple[str, ...]
    initialization: dict[str, Any]
    max_iter: int = 20
    tol: float = 1e-3
    student_t_dofs: int = 4
    transition_inertia: float = 0.995
    random_state: int = 7
    min_durations: tuple[int, int, int] = (50, 50, 50)
    max_duration: int = 100
    duration_means: tuple[float, float, float] = (75.0, 75.0, 75.0)
    allowed_start_states: tuple[str, ...] = ("ARM",)
    allowed_end_states: tuple[str, ...] = ("ARM",)
    model: DenseHSMM | None = field(default=None, init=False)
    means_: np.ndarray | None = field(default=None, init=False)
    variances_: np.ndarray | None = field(default=None, init=False)

    def fit(
        self,
        X: list[np.ndarray],
        observation_masks: list[np.ndarray] | None = None,
    ) -> "CompartmentHSMM":
        if not X or any(array.ndim != 2 for array in X):
            raise ValueError("X must be a non-empty list of 2D sequence arrays")
        self.means_, self.variances_ = _seed_parameters(
            X, self.feature_names, self.initialization, observation_masks
        )
        distributions = [
            StudentT(
                dofs=self.student_t_dofs,
                means=mean,
                covs=variance,
                covariance_type="diag",
            )
            for mean, variance in zip(self.means_, self.variances_)
        ]
        self.model = DenseHSMM(
            distributions=distributions,
            edges=_initial_transitions(),
            starts=_boundary_probabilities(self.allowed_start_states),
            ends=_boundary_probabilities(self.allowed_end_states),
            min_duration=self.min_durations,
            max_duration=self.max_duration,
            duration_means=self.duration_means,
            max_iter=self.max_iter,
            tol=self.tol,
            inertia=self.transition_inertia,
            random_state=self.random_state,
            verbose=False,
        )
        self.model.fit(
            [np.asarray(array, dtype=np.float32) for array in X],
            observation_mask=observation_masks,
        )
        # Pomegranate can collapse a diagonal variance to exactly zero when a
        # seeded state sees an almost constant track. Keep emission likelihoods
        # finite for serialization and future prediction.
        with torch.no_grad():
            for distribution in self.model.distributions:
                distribution.covs.clamp_(min=1e-4)
                distribution._reset_cache()
        self.means_ = np.stack(
            [distribution.means.detach().cpu().numpy() for distribution in self.model.distributions]
        )
        self.variances_ = np.stack(
            [distribution.covs.detach().cpu().numpy() for distribution in self.model.distributions]
        )
        return self

    def _check_fitted(self) -> DenseHSMM:
        if self.model is None:
            raise RuntimeError("CompartmentHSMM must be fitted first")
        return self.model

    def decode(
        self,
        X: np.ndarray,
        observation_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        model = self._check_fitted()
        values = np.asarray(X, dtype=np.float32)[None, ...]
        mask = (
            None
            if observation_mask is None
            else np.asarray(observation_mask, dtype=bool)[None, ...]
        )
        calls = model.viterbi(values, observation_mask=mask)[0].detach().cpu().numpy()
        posterior = (
            model.predict_proba(values, observation_mask=mask)[0].detach().cpu().numpy()
        )
        return calls.astype(int), posterior

    def to_dict(self) -> dict[str, Any]:
        model = self._check_fitted()
        return {
            "student_t_dofs": self.student_t_dofs,
            "means": self.means_.tolist(),
            "variances": self.variances_.tolist(),
            "transitions": np.exp(model.edges.detach().cpu().numpy()).tolist(),
            "starts": np.exp(model.starts.detach().cpu().numpy()).tolist(),
            "ends": np.exp(model.ends.detach().cpu().numpy()).tolist(),
            "allowed_start_states": list(self.allowed_start_states),
            "allowed_end_states": list(self.allowed_end_states),
            "duration_probabilities": model.duration_probs.detach().cpu().numpy().tolist(),
            "min_durations": model.min_duration.detach().cpu().numpy().tolist(),
        }

    @classmethod
    def from_dict(
        cls,
        feature_names: tuple[str, ...],
        initialization: dict[str, Any],
        parameters: Mapping[str, Any],
    ) -> "CompartmentHSMM":
        means = np.asarray(parameters["means"], dtype=np.float32)
        variances = np.asarray(parameters["variances"], dtype=np.float32)
        expected = (len(STATES), len(feature_names))
        if means.shape != expected or variances.shape != expected:
            raise ValueError("Emission parameters do not match states and core tracks")
        if not np.isfinite(means).all() or not np.isfinite(variances).all() or (variances <= 0).any():
            raise ValueError("Emission parameters must be finite with positive variances")
        dofs = int(parameters["student_t_dofs"])
        # Legacy models did not record boundary configuration. Their stored
        # probabilities remain authoritative, so retain the unconstrained
        # labels for provenance when those fields are absent.
        result = cls(
            feature_names=feature_names,
            initialization=initialization,
            student_t_dofs=dofs,
            allowed_start_states=tuple(parameters.get("allowed_start_states", STATES)),
            allowed_end_states=tuple(parameters.get("allowed_end_states", STATES)),
        )
        _boundary_probabilities(result.allowed_start_states)
        _boundary_probabilities(result.allowed_end_states)
        distributions = [
            StudentT(
                dofs=dofs,
                means=mean,
                covs=variance,
                covariance_type="diag",
            )
            for mean, variance in zip(means, variances)
        ]
        durations = np.asarray(parameters["duration_probabilities"], dtype=np.float32)
        result.model = DenseHSMM(
            distributions=distributions,
            edges=np.asarray(parameters["transitions"], dtype=np.float32),
            starts=np.asarray(parameters["starts"], dtype=np.float32),
            ends=np.asarray(parameters["ends"], dtype=np.float32),
            duration_probs=durations,
            min_duration=tuple(int(value) for value in parameters["min_durations"]),
            max_duration=durations.shape[1],
            max_iter=1,
            random_state=7,
        )
        result.means_ = means
        result.variances_ = variances
        result.min_durations = tuple(int(value) for value in parameters["min_durations"])
        result.max_duration = durations.shape[1]
        return result

    def transition_matrix(self) -> np.ndarray:
        probabilities = np.exp(self._check_fitted().edges.detach().cpu().numpy())
        return probabilities / probabilities.sum(axis=1, keepdims=True)
