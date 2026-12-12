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
    a = np.asarray(p, dtype=float)
    if a.ndim == 0 or a.shape[-1] == 0 or not np.all(np.isfinite(a)):
        raise ValueError("probabilities need a nonempty answer axis and finite values")
    a = np.clip(a, 0.0, None)
    with np.errstate(over="ignore"):
        total = a.sum(axis=-1, keepdims=True)
    if np.any(total == 0):
        raise ValueError("each distribution needs positive total mass")
    finite_total = np.isfinite(total)
    if not np.all(finite_total):
        a /= np.where(finite_total, 1.0, a.max(axis=-1, keepdims=True))
        total = a.sum(axis=-1, keepdims=True)
    return a / total


def softmax(z: ArrayLike, axis: int = -1) -> NDArray[np.float64]:
    a = np.asarray(z, dtype=float)
    if a.ndim == 0 or np.any(np.isnan(a) | np.isposinf(a)):
        raise ValueError("logits must be finite or negative infinity and have an answer axis")
    peak = a.max(axis=axis, keepdims=True)
    if np.any(np.isneginf(peak)):
        raise ValueError("each distribution needs at least one finite logit")
    with np.errstate(over="ignore", under="ignore"):
        e = np.exp(a - peak)
    return e / e.sum(axis=axis, keepdims=True)


def sqrt_embed(p: ArrayLike) -> NDArray[np.float64]:
    """psi(p) = sqrt(p): a point on the unit sphere."""
    return np.sqrt(normalize(p))


def _same_answer_space(p: ArrayLike, q: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    pp, qq = normalize(p), normalize(q)
    if pp.shape[-1] != qq.shape[-1]:
        raise ValueError("distributions must have the same number of answers")
    return pp, qq


def bhattacharyya(p: ArrayLike, q: ArrayLike) -> NDArray[np.float64]:
    """Bhattacharyya coefficient = inner product of the sphere embeddings."""
    pp, qq = _same_answer_space(p, q)
    return np.clip(np.sum(np.sqrt(pp) * np.sqrt(qq), axis=-1), 0.0, 1.0)


def fisher_rao(p: ArrayLike, q: ArrayLike) -> NDArray[np.float64]:
    """Fisher-Rao geodesic distance on the simplex, in [0, pi]."""
    half_chord = hellinger(p, q) / np.sqrt(2.0)
    return np.minimum(4.0 * np.arcsin(half_chord), np.pi)


def hellinger(p: ArrayLike, q: ArrayLike) -> NDArray[np.float64]:
    """Hellinger distance = chordal distance on the sphere / sqrt(2), in [0, 1]."""
    pp, qq = _same_answer_space(p, q)
    chord = np.hypot.reduce(np.sqrt(pp) - np.sqrt(qq), axis=-1)
    return np.minimum(chord / np.sqrt(2.0), 1.0)


def kl(p: ArrayLike, q: ArrayLike) -> NDArray[np.float64]:
    """KL(p || q) in nats, infinite when q gives zero mass to any answer with p > 0."""
    pp, qq = _same_answer_space(p, q)
    delta = pp - qq
    close = (qq > 0) & (np.abs(delta) <= 1e-4 * qq)
    relative = np.divide(delta, qq, out=np.zeros_like(delta), where=close)
    # The linear terms cancel over the distribution. Expand the remaining
    # log1p expression near equality to retain the quadratic contribution.
    near = delta * relative * (0.5 - relative / 6 + relative**2 / 12 - relative**3 / 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        direct = np.where(pp > 0, pp * (np.log(pp) - np.log(qq)) - delta, qq)
    terms = np.where(close, near, direct)
    return np.maximum(terms.sum(axis=-1), 0.0)


def entropy(p: ArrayLike) -> NDArray[np.float64]:
    """Shannon entropy in nats."""
    pp = normalize(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(pp > 0, -pp * np.log(pp), 0.0)
    return terms.sum(axis=-1)


def temper(p: ArrayLike, tau: float) -> NDArray[np.float64]:
    """Leap operator T_tau: p -> p^(1/tau) / Z.

    tau > 1 widens the leap into low-probability regions, tau < 1 sharpens,
    tau = 1 is the identity. Entropy is non-decreasing in tau."""
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive")
    pp = normalize(p)
    if tau == 1:
        return pp
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
        logp = np.log(pp)
        return softmax((logp - logp.max(axis=-1, keepdims=True)) / tau)


@dataclass(frozen=True)
class PredictiveState:
    """A point (or batch of points) of the predictive simplex.

    probs has shape (..., K); the last axis is the answer space."""

    probs: NDArray[np.float64]

    def __post_init__(self) -> None:
        p = normalize(self.probs)
        p.setflags(write=False)
        object.__setattr__(self, "probs", p)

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
        if tau == 1:
            return self
        return PredictiveState(temper(self.probs, tau))

    def fisher_rao(self, other: PredictiveState) -> NDArray[np.float64]:
        return fisher_rao(self.probs, other.probs)

    def hellinger(self, other: PredictiveState) -> NDArray[np.float64]:
        return hellinger(self.probs, other.probs)

    def kl(self, other: PredictiveState) -> NDArray[np.float64]:
        return kl(self.probs, other.probs)

    def prob_of(self, y: ArrayLike) -> NDArray[np.float64]:
        """p(y) for an index or an array of indices matching the batch shape."""
        idx = np.asarray(y)
        if idx.ndim == 0 or self.probs.ndim == 1:
            return self.probs[..., idx]
        if idx.shape != self.probs.shape[:-1]:
            raise ValueError("indices must match the batch shape")
        return np.take_along_axis(self.probs, idx[..., None], axis=-1)[..., 0]

    def sample(self, rng: np.random.Generator, tau: float = 1.0) -> NDArray[np.int64]:
        """Sample answers after applying the leap operator."""
        q = temper(self.probs, tau)
        if q.ndim == 1:
            return np.asarray(rng.choice(self.k, p=q))
        cdf = q.cumsum(axis=-1)
        cdf /= cdf[..., -1:]
        u = rng.random(q.shape[:-1])[..., None]
        return np.count_nonzero(cdf <= u, axis=-1).astype(np.int64)
