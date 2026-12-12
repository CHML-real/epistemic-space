"""P: the predictive simplex Delta^{K-1} with the Fisher-Rao metric.

The square-root map psi(p) = sqrt(p) sends the simplex onto the positive
orthant of the unit sphere S^{K-1} in R^K. Under psi the Fisher-Rao distance
equals twice the great-circle angle:

    d_FR(p, q) = 2 * arccos( sum_y sqrt(p_y q_y) )

This is the only *derived* correspondence with a Hilbert space used by the
research programme; everything else quantum-flavoured is an analogy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

EPS = 1e-12

__all__ = [
    "PredictiveState",
    "normalize",
    "softmax",
    "sqrt_embed",
    "bhattacharyya",
    "fisher_rao",
    "hellinger",
    "kl",
    "entropy",
    "temper",
]


def normalize(p: ArrayLike) -> NDArray[np.float64]:
    """Clip negatives and renormalise along the last axis."""
    a = np.clip(np.asarray(p, dtype=float), 0.0, None)
    s = a.sum(axis=-1, keepdims=True)
    if np.any(s <= 0):
        raise ValueError("each distribution needs positive total mass")
    return a / s


def softmax(z: ArrayLike, axis: int = -1) -> NDArray[np.float64]:
    a = np.asarray(z, dtype=float)
    a = a - a.max(axis=axis, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=axis, keepdims=True)


def sqrt_embed(p: ArrayLike) -> NDArray[np.float64]:
    """psi(p) = sqrt(p): a point on the unit sphere."""
    return np.sqrt(normalize(p))


def bhattacharyya(p: ArrayLike, q: ArrayLike) -> NDArray[np.float64]:
    """Bhattacharyya coefficient = inner product of the sphere embeddings."""
    return np.clip(np.sum(sqrt_embed(p) * sqrt_embed(q), axis=-1), 0.0, 1.0)


def fisher_rao(p: ArrayLike, q: ArrayLike) -> NDArray[np.float64]:
    """Fisher-Rao geodesic distance on the simplex, in [0, pi]."""
    return 2.0 * np.arccos(bhattacharyya(p, q))


def hellinger(p: ArrayLike, q: ArrayLike) -> NDArray[np.float64]:
    """Hellinger distance = chordal distance on the sphere / sqrt(2), in [0, 1]."""
    return np.sqrt(np.clip(1.0 - bhattacharyya(p, q), 0.0, 1.0))


def kl(p: ArrayLike, q: ArrayLike) -> NDArray[np.float64]:
    """KL(p || q) in nats (q is clipped away from zero)."""
    pp, qq = normalize(p), np.clip(normalize(q), EPS, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(pp > 0, pp * (np.log(np.clip(pp, EPS, 1.0)) - np.log(qq)), 0.0)
    return terms.sum(axis=-1)


def entropy(p: ArrayLike) -> NDArray[np.float64]:
    """Shannon entropy in nats."""
    pp = normalize(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(pp > 0, -pp * np.log(np.clip(pp, EPS, 1.0)), 0.0)
    return terms.sum(axis=-1)


def temper(p: ArrayLike, tau: float) -> NDArray[np.float64]:
    """Leap operator T_tau: p -> p^(1/tau) / Z.

    tau > 1 widens the leap into low-probability regions, tau < 1 sharpens,
    tau = 1 is the identity. Entropy is non-decreasing in tau."""
    if tau <= 0:
        raise ValueError("tau must be positive")
    logp = np.log(np.clip(normalize(p), EPS, 1.0)) / tau
    return softmax(logp)


@dataclass(frozen=True)
class PredictiveState:
    """A point (or batch of points) of the predictive simplex.

    probs has shape (..., K); the last axis is the answer space."""

    probs: NDArray[np.float64]

    def __post_init__(self) -> None:
        object.__setattr__(self, "probs", normalize(self.probs))

    @classmethod
    def from_logits(cls, logits: ArrayLike) -> PredictiveState:
        return cls(softmax(logits))

    @property
    def k(self) -> int:
        return int(self.probs.shape[-1])

    def entropy(self) -> NDArray[np.float64]:
        return entropy(self.probs)

    def sqrt_embed(self) -> NDArray[np.float64]:
        return sqrt_embed(self.probs)

    def temper(self, tau: float) -> PredictiveState:
        return PredictiveState(temper(self.probs, tau))

    def fisher_rao(self, other: PredictiveState) -> NDArray[np.float64]:
        return fisher_rao(self.probs, other.probs)

    def hellinger(self, other: PredictiveState) -> NDArray[np.float64]:
        return hellinger(self.probs, other.probs)

    def kl(self, other: PredictiveState) -> NDArray[np.float64]:
        return kl(self.probs, other.probs)

    def prob_of(self, y: ArrayLike) -> NDArray[np.float64]:
        """p(y) for an index (or one index per batch row)."""
        idx = np.asarray(y)
        if self.probs.ndim == 1:
            return self.probs[idx]
        return np.take_along_axis(self.probs, idx.reshape(-1, 1), axis=-1)[:, 0]

    def sample(self, rng: np.random.Generator, tau: float = 1.0) -> NDArray[np.int64]:
        """Sample answers after applying the leap operator."""
        q = temper(self.probs, tau)
        if q.ndim == 1:
            return np.asarray(rng.choice(self.k, p=q))
        u = rng.random((q.shape[0], 1))
        return (q.cumsum(axis=1) < u).sum(axis=1).clip(max=self.k - 1)
