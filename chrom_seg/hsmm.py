"""A small Torch-backed explicit-duration HMM.

``DenseHSMM`` follows the public inference conventions of Pomegranate's
``DenseHMM`` while adding an explicit discrete duration distribution for each
state. Emission objects are unmodified Pomegranate distributions.

The first implementation keeps transition and duration probabilities fixed
during fitting. Emission distributions are updated from HSMM posterior state
responsibilities. This is deliberate: it provides stable duration-aware
decoding before adding a more involved expected-segment transition update.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import torch
from pomegranate.hmm import DenseHMM


LOGGER = logging.getLogger(__name__)


def _forward_one_torch(
    emission: torch.Tensor,
    edges: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    duration_log: torch.Tensor,
    max_duration: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Explicit-duration forward recursion using Torch tensor operations."""

    length, k = emission.shape
    alpha = torch.full(
        (length + 1, k), float("-inf"), dtype=emission.dtype, device=emission.device
    )
    cumulative = torch.cat(
        [torch.zeros((1, k), dtype=emission.dtype, device=emission.device), emission.cumsum(0)]
    )
    for end in range(1, length + 1):
        count = min(max_duration, end)
        durations = torch.arange(1, count + 1, dtype=torch.long, device=emission.device)
        segment_starts = end - durations
        segment = cumulative[end].unsqueeze(0) - cumulative[segment_starts]
        prefix = torch.logsumexp(
            alpha[segment_starts].unsqueeze(2) + edges.unsqueeze(0), dim=1
        )
        at_origin = segment_starts == 0
        if bool(torch.any(at_origin)):
            prefix[at_origin] = starts
        scores = prefix + duration_log[:, durations - 1].T + segment
        alpha[end] = torch.logsumexp(scores, dim=0)
    logp = torch.logsumexp(alpha[length] + ends, dim=0)
    return alpha, cumulative, logp


def _backward_one_torch(
    emission: torch.Tensor,
    cumulative: torch.Tensor,
    edges: torch.Tensor,
    ends: torch.Tensor,
    duration_log: torch.Tensor,
    max_duration: int,
) -> torch.Tensor:
    """Explicit-duration backward recursion using Torch tensor operations."""

    length, k = emission.shape
    beta = torch.full(
        (length + 1, k), float("-inf"), dtype=emission.dtype, device=emission.device
    )
    beta[length] = ends
    for start in range(length - 1, -1, -1):
        count = min(max_duration, length - start)
        durations = torch.arange(1, count + 1, dtype=torch.long, device=emission.device)
        segment_ends = start + durations
        segment = cumulative[segment_ends] - cumulative[start].unsqueeze(0)
        suffix = torch.logsumexp(
            edges.unsqueeze(0) + beta[segment_ends].unsqueeze(1), dim=2
        )
        at_end = segment_ends == length
        if bool(torch.any(at_end)):
            suffix[at_end] = ends
        scores = duration_log[:, durations - 1].T + segment + suffix
        beta[start] = torch.logsumexp(scores, dim=0)
    return beta


def _posteriors_one_torch(
    emission: torch.Tensor,
    edges: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    duration_log: torch.Tensor,
    max_duration: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward-backward statistics using Torch tensor operations."""

    alpha, cumulative, logp = _forward_one_torch(
        emission, edges, starts, ends, duration_log, max_duration
    )
    beta = _backward_one_torch(
        emission, cumulative, edges, ends, duration_log, max_duration
    )
    length, k = emission.shape
    responsibility_diff = torch.zeros(
        (length + 1, k), dtype=emission.dtype, device=emission.device
    )
    state_starts = torch.zeros((k,), dtype=emission.dtype, device=emission.device)
    state_ends = torch.zeros((k,), dtype=emission.dtype, device=emission.device)
    transition_counts = torch.zeros((k, k), dtype=emission.dtype, device=emission.device)
    for start in range(length):
        count = min(max_duration, length - start)
        durations = torch.arange(1, count + 1, dtype=torch.long, device=emission.device)
        segment_ends = start + durations
        segment = cumulative[segment_ends] - cumulative[start].unsqueeze(0)
        suffix = torch.logsumexp(
            edges.unsqueeze(0) + beta[segment_ends].unsqueeze(1), dim=2
        )
        at_end = segment_ends == length
        if bool(torch.any(at_end)):
            suffix[at_end] = ends
        if start == 0:
            prefix = starts
        else:
            prefix = torch.logsumexp(alpha[start].unsqueeze(1) + edges, dim=0)
        log_segment_posterior = (
            prefix.unsqueeze(0) + duration_log[:, durations - 1].T
            + segment + suffix - logp
        )
        segment_posterior = torch.exp(log_segment_posterior)
        responsibility_diff[start] += segment_posterior.sum(dim=0)
        responsibility_diff.index_add_(0, segment_ends, -segment_posterior)
        if start == 0:
            state_starts += segment_posterior.sum(dim=0)
        if bool(torch.any(at_end)):
            state_ends += segment_posterior[at_end].sum(dim=0)
        if start > 0:
            continuation = duration_log[:, durations - 1].T + segment + suffix - logp
            joint = (
                alpha[start].reshape(k, 1, 1)
                + edges.reshape(k, k, 1)
                + continuation.T.unsqueeze(0)
            )
            transition_counts += torch.exp(torch.logsumexp(joint, dim=2))
    responsibilities = responsibility_diff[:-1].cumsum(dim=0).clamp_min(0.0)
    responsibilities = responsibilities / responsibilities.sum(dim=1, keepdim=True)
    return responsibilities, state_starts, state_ends, transition_counts, logp


def _viterbi_one_torch(
    emission: torch.Tensor,
    edges: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    duration_log: torch.Tensor,
    max_duration: int,
) -> torch.Tensor:
    """Duration-constrained Viterbi recursion using Torch tensor operations."""

    length, k = emission.shape
    cumulative = torch.cat([
        torch.zeros((1, k), dtype=emission.dtype, device=emission.device),
        emission.cumsum(0),
    ])
    delta = torch.full(
        (length + 1, k), float("-inf"), dtype=emission.dtype, device=emission.device
    )
    previous_state = torch.full(
        (length + 1, k), -1, dtype=torch.long, device=emission.device
    )
    previous_duration = torch.zeros(
        (length + 1, k), dtype=torch.long, device=emission.device
    )
    state_indices = torch.arange(k, dtype=torch.long, device=emission.device)
    for end in range(1, length + 1):
        count = min(max_duration, end)
        durations = torch.arange(1, count + 1, dtype=torch.long, device=emission.device)
        segment_starts = end - durations
        segment = cumulative[end].unsqueeze(0) - cumulative[segment_starts]
        transition_scores = delta[segment_starts].unsqueeze(2) + edges.unsqueeze(0)
        prefix, prior_state = transition_scores.max(dim=1)
        at_origin = segment_starts == 0
        if bool(torch.any(at_origin)):
            prefix[at_origin] = starts
            prior_state[at_origin] = -1
        scores = prefix + duration_log[:, durations - 1].T + segment
        delta[end], duration_index = scores.max(dim=0)
        previous_duration[end] = durations[duration_index]
        previous_state[end] = prior_state[duration_index, state_indices]
    state = int(torch.argmax(delta[length] + ends))
    path = torch.empty(length, dtype=torch.long, device=emission.device)
    end = length
    while end > 0:
        duration = int(previous_duration[end, state])
        if duration <= 0:
            raise RuntimeError("No valid HSMM Viterbi path under the duration constraints")
        path[end - duration:end] = state
        state = int(previous_state[end, state])
        end -= duration
    return path


class DenseHSMM(DenseHMM):
    """Dense HSMM with Pomegranate-compatible emission distributions.

    Parameters are the usual ``DenseHMM`` parameters plus:

    ``duration_probs``
        Array of shape ``(n_states, max_duration)``. Column ``d-1`` is the
        probability of a segment lasting ``d`` observations.
    ``min_duration``
        Either one minimum duration or one per state. Durations below this
        value are assigned zero probability.
    """

    def __init__(self, *args, duration_probs=None, min_duration=1, max_duration=100,
                 duration_means=None, **kwargs):
        super().__init__(*args, **kwargs)
        k = self.k
        if duration_probs is None:
            if duration_means is None:
                duration_means = [max(2.0, max_duration / 3.0)] * k
            duration_probs = self._make_duration_probs(duration_means, max_duration, k)
        duration_probs = torch.as_tensor(duration_probs, dtype=self.dtype, device=self.device)
        if duration_probs.ndim != 2 or duration_probs.shape[0] != k:
            raise ValueError("duration_probs must have shape (n_states, max_duration)")
        if (duration_probs < 0).any() or (duration_probs.sum(dim=1) <= 0).any():
            raise ValueError("duration_probs must be non-negative with positive row sums")
        duration_probs = duration_probs / duration_probs.sum(dim=1, keepdim=True)
        self.duration_probs = duration_probs
        self.max_duration = int(duration_probs.shape[1])
        self.min_duration = self._state_vector(min_duration, k)
        if (self.min_duration < 1).any() or (self.min_duration > self.max_duration).any():
            raise ValueError("min_duration must be between 1 and max_duration")

    @staticmethod
    def _make_duration_probs(means, max_duration, k):
        values = torch.arange(1, max_duration + 1, dtype=torch.float32)
        rows = []
        for mean in means:
            # Discrete exponential duration prior, truncated at max_duration.
            row = torch.exp(-values / max(float(mean), 1.0))
            rows.append(row)
        return torch.stack(rows).numpy()

    @staticmethod
    def _state_vector(value, k):
        if np.isscalar(value):
            return torch.full((k,), int(value), dtype=torch.long)
        result = torch.as_tensor(value, dtype=torch.long)
        if result.shape != (k,):
            raise ValueError("state-specific parameter must have one value per state")
        return result

    def _emissions(self, X=None, emissions=None, priors=None, observation_mask=None):
        if emissions is not None:
            result = torch.as_tensor(emissions, dtype=self.dtype, device=self.device)
            if result.ndim != 3 or result.shape[-1] != self.k:
                raise ValueError("emissions must have shape (batch, length, n_states)")
        else:
            result = self._emission_matrix(X, priors=priors)
        if observation_mask is not None:
            mask = torch.as_tensor(observation_mask, dtype=torch.bool, device=self.device)
            if mask.shape != result.shape[:2]:
                raise ValueError("observation_mask must have shape (batch, length)")
            result = torch.where(mask.unsqueeze(-1), result, torch.zeros_like(result))
        return result

    def _duration_log_probs(self):
        result = torch.log(self.duration_probs)
        for state, minimum in enumerate(self.min_duration.tolist()):
            if minimum > 1:
                result[state, : minimum - 1] = float("-inf")
        return result

    def _one_forward(self, emission):
        return _forward_one_torch(
            emission,
            self.edges,
            self.starts,
            self.ends,
            self._duration_log_probs(),
            self.max_duration,
        )

    def _one_backward(self, emission, cumulative):
        return _backward_one_torch(
            emission,
            cumulative,
            self.edges,
            self.ends,
            self._duration_log_probs(),
            self.max_duration,
        )

    def _one_posteriors(self, emission):
        return _posteriors_one_torch(
            emission,
            self.edges,
            self.starts,
            self.ends,
            self._duration_log_probs(),
            self.max_duration,
        )

    def forward(self, X=None, emissions=None, priors=None, observation_mask=None):
        values = self._emissions(X, emissions, priors, observation_mask)
        return torch.stack([self._one_forward(item)[0][1:] for item in values])

    def backward(self, X=None, emissions=None, priors=None, observation_mask=None):
        values = self._emissions(X, emissions, priors, observation_mask)
        result = []
        for item in values:
            _, cumulative, _ = self._one_forward(item)
            result.append(self._one_backward(item, cumulative)[:-1])
        return torch.stack(result)

    def forward_backward(self, X=None, emissions=None, priors=None, observation_mask=None):
        values = self._emissions(X, emissions, priors, observation_mask)
        result = [self._one_posteriors(item) for item in values]
        responsibilities = torch.stack([item[0].log() for item in result])
        starts = torch.stack([item[1] for item in result])
        ends = torch.stack([item[2] for item in result])
        transitions = torch.stack([item[3] for item in result])
        logps = torch.stack([item[4] for item in result])
        return transitions, responsibilities, starts, ends, logps

    def predict_log_proba(self, X, priors=None, observation_mask=None):
        return self.forward_backward(
            X, priors=priors, observation_mask=observation_mask
        )[1]

    def predict_proba(self, X, priors=None, observation_mask=None):
        return torch.exp(
            self.predict_log_proba(
                X, priors=priors, observation_mask=observation_mask
            )
        )

    def predict(self, X, priors=None, observation_mask=None):
        return torch.argmax(
            self.predict_log_proba(
                X, priors=priors, observation_mask=observation_mask
            ),
            dim=-1,
        )

    def viterbi(self, X=None, emissions=None, priors=None, observation_mask=None):
        """Return the most likely duration-constrained state path."""
        emissions = self._emissions(
            X, emissions=emissions, priors=priors,
            observation_mask=observation_mask,
        )
        duration_log = self._duration_log_probs()
        paths = [
            _viterbi_one_torch(
                emission,
                self.edges,
                self.starts,
                self.ends,
                duration_log,
                self.max_duration,
            )
            for emission in emissions
        ]
        return torch.stack(paths)

    def log_probability(self, X, priors=None, observation_mask=None):
        return self.forward_backward(
            X, priors=priors, observation_mask=observation_mask
        )[4]

    def probability(self, X, priors=None, observation_mask=None):
        return torch.exp(
            self.log_probability(
                X, priors=priors, observation_mask=observation_mask
            )
        )

    def fit(self, X, sample_weight=None, priors=None, observation_mask=None):
        """Fit emission distributions using HSMM posterior responsibilities."""
        if isinstance(X, torch.Tensor) and X.ndim == 3:
            sequences = [item for item in X]
        elif isinstance(X, np.ndarray) and X.ndim == 3:
            sequences = [torch.as_tensor(item, dtype=self.dtype) for item in X]
        else:
            sequences = [torch.as_tensor(item, dtype=self.dtype) for item in X]
        if observation_mask is None:
            masks = [torch.ones(len(sequence), dtype=torch.bool) for sequence in sequences]
        elif isinstance(observation_mask, (np.ndarray, torch.Tensor)) and observation_mask.ndim == 2:
            masks = [torch.as_tensor(item, dtype=torch.bool) for item in observation_mask]
        else:
            masks = [torch.as_tensor(item, dtype=torch.bool) for item in observation_mask]
        if len(masks) != len(sequences) or any(len(mask) != len(sequence) for mask, sequence in zip(masks, sequences)):
            raise ValueError("observation_mask must align with X sequences")

        last_logp = None
        for iteration in range(1, self.max_iter + 1):
            logp = torch.tensor(0.0, dtype=self.dtype)
            for sequence, mask in zip(sequences, masks):
                emissions = self._emission_matrix(sequence.unsqueeze(0))
                mask = mask.to(device=self.device)
                emissions = self._emissions(
                    emissions=emissions, observation_mask=mask.unsqueeze(0)
                )
                _, responsibilities, _, _, logps = self.forward_backward(
                    emissions=emissions
                )
                weights = responsibilities.exp()[0] * mask.unsqueeze(-1)
                for state, distribution in enumerate(self.distributions):
                    distribution.summarize(sequence, sample_weight=weights[:, state:state + 1])
                logp = logp + logps[0]
            for distribution in self.distributions:
                distribution.from_summaries()
            current_logp = float(logp)
            change = None if last_logp is None else current_logp - float(last_logp)
            if change is None:
                LOGGER.info(
                    "HSMM iteration %d/%d: log likelihood %.3f",
                    iteration, self.max_iter, current_logp,
                )
            else:
                LOGGER.info(
                    "HSMM iteration %d/%d: log likelihood %.3f (change %+.3g)",
                    iteration, self.max_iter, current_logp, change,
                )
            if change is not None and abs(change) < self.tol:
                LOGGER.info(
                    "HSMM converged after %d iteration(s) (tolerance %.3g)",
                    iteration, self.tol,
                )
                break
            last_logp = logp
        return self
