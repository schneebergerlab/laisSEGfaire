"""Fixed, threshold-calibrated binary HSMMs for accessory tracks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pomegranate.distributions import StudentT

from .features import transform_values
from .hsmm import DenseHSMM
from .io import BinnedSequence


@dataclass
class AccessoryTrackHSMM:
    """Presence/absence HSMM whose evidence is calibrated by a raw threshold.

    ``transition_width`` is also expressed on the raw BigWig scale. It controls
    the interval over which evidence changes from absence to presence. The HSMM
    makes the final call; there is intentionally no post-decoding raw gate.
    """

    name: str
    specification: dict[str, Any]
    model: DenseHSMM = field(init=False)

    def __post_init__(self) -> None:
        probability = float(self.specification["transition_probability"])
        dummy_distributions = [
            StudentT(
                4,
                means=np.asarray([float(index)], dtype=np.float32),
                covs=np.ones(1, dtype=np.float32),
                covariance_type="diag",
            )
            for index in range(2)
        ]
        self.model = DenseHSMM(
            distributions=dummy_distributions,
            edges=np.asarray(
                [[1.0 - probability, probability], [probability, 1.0 - probability]],
                dtype=np.float32,
            ),
            starts=np.asarray([0.99, 0.01], dtype=np.float32),
            ends=np.ones(2, dtype=np.float32),
            min_duration=(1, int(self.specification["min_duration_bins"])),
            max_duration=int(self.specification["max_duration_bins"]),
            duration_means=(40.0, float(self.specification["mean_duration_bins"])),
            max_iter=1,
            random_state=7,
        )

    def _emissions(self, sequence: BinnedSequence) -> np.ndarray:
        raw = sequence.bins[self.name].to_numpy(dtype=float, copy=True)
        normalization = self.specification["normalization"]
        threshold = float(self.specification["threshold"])
        width = float(self.specification["transition_width"])
        transformed = transform_values(raw, normalization)
        transformed_threshold = float(
            transform_values(np.asarray([threshold]), normalization)[0]
        )
        bounds = transform_values(
            np.asarray([threshold - width, threshold + width]), normalization
        )
        transformed_width = max(float(abs(bounds[1] - bounds[0]) / 2.0), 1e-6)
        transformed = np.where(np.isfinite(transformed), transformed, transformed_threshold)
        log_odds = np.clip(
            (transformed - transformed_threshold) / transformed_width, -40.0, 40.0
        )
        presence = 1.0 / (1.0 + np.exp(-log_odds))
        presence = np.clip(presence, 1e-7, 1.0 - 1e-7)
        emissions = np.column_stack([np.log1p(-presence), np.log(presence)])
        return emissions[None, ...].astype(np.float32)

    def call(self, sequence: BinnedSequence) -> tuple[np.ndarray, np.ndarray]:
        """Return the Viterbi calls and their precomputed emission matrix."""

        emissions = self._emissions(sequence)
        calls = self.model.viterbi(emissions=emissions)[0].detach().cpu().numpy()
        return calls == 1, emissions

    def posterior(self, emissions: np.ndarray) -> np.ndarray:
        """Return presence posteriors for a matrix returned by :meth:`call`."""

        return (
            self.model.forward_backward(emissions=emissions)[1][0, :, 1]
            .exp()
            .detach()
            .cpu()
            .numpy()
        )

    def predict(self, sequence: BinnedSequence) -> tuple[np.ndarray, np.ndarray]:
        """Return Viterbi calls and posterior probabilities for one sequence."""

        calls, emissions = self.call(sequence)
        return calls, self.posterior(emissions)
