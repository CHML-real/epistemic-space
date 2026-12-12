"""X: the prompt space ordered by information refinement.

A prompt reveals a subset of the context variables. Revealing more never
loses information, so masks form a lattice under set inclusion:
meet = intersection (what both reveal), join = union.

Completeness measures how much of the *reducible* uncertainty the prompt
removes. A complete prompt (C = 1) still leaves the world's own uncertainty
H(Y | full context): completeness is not truth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["PromptState", "completeness"]


def completeness(h_prior: ArrayLike, h_obs: ArrayLike, h_full: ArrayLike) -> NDArray[np.float64]:
    """C = (H(Y) - H(Y|x_obs)) / (H(Y) - H(Y|c_full)), clipped to [0, 1].

    Returns 1 where the full context removes no uncertainty at all."""
    hp, ho, hf = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (h_prior, h_obs, h_full)))
    if any(np.any(~np.isfinite(h) | (h < 0)) for h in (hp, ho, hf)):
        raise ValueError("entropies must be finite and non-negative")
    denom = hp - hf
    tolerance = 4 * np.finfo(float).eps * np.maximum(hp, hf)
    if np.any(denom < -tolerance):
        raise ValueError("full-context entropy cannot exceed prior entropy")
    removed = np.clip(hp - ho, 0.0, np.maximum(denom, 0.0))
    return np.divide(removed, denom, out=np.ones_like(denom), where=denom > 0)


@dataclass(frozen=True)
class PromptState:
    """Which of m context variables a prompt reveals (True = observed)."""

    mask: tuple[bool, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "mask", tuple(bool(x) for x in self.mask))

    @classmethod
    def full(cls, m: int) -> PromptState:
        return cls((True,) * m)

    @classmethod
    def empty(cls, m: int) -> PromptState:
        return cls((False,) * m)

    @classmethod
    def random(cls, m: int, mask_rate: float, rng: np.random.Generator) -> PromptState:
        return cls(tuple((rng.random(m) >= mask_rate).tolist()))

    @property
    def m(self) -> int:
        return len(self.mask)

    @property
    def n_observed(self) -> int:
        return sum(self.mask)

    def arr(self) -> NDArray[np.bool_]:
        return np.asarray(self.mask, dtype=bool)

    def refines(self, other: PromptState) -> bool:
        """self reveals at least everything other reveals (self >= other in information)."""
        self._same_m(other)
        return all(a or not b for a, b in zip(self.mask, other.mask, strict=True))

    def meet(self, other: PromptState) -> PromptState:
        self._same_m(other)
        return PromptState(tuple(a and b for a, b in zip(self.mask, other.mask, strict=True)))

    def join(self, other: PromptState) -> PromptState:
        self._same_m(other)
        return PromptState(tuple(a or b for a, b in zip(self.mask, other.mask, strict=True)))

    def apply(self, c: ArrayLike, fill: float = 0.5) -> NDArray[np.float64]:
        """Context as the model sees it: unobserved variables replaced by fill."""
        context = np.asarray(c, dtype=float)
        if context.ndim == 0 or context.shape[-1] != self.m:
            raise ValueError("context must have one value per prompt variable")
        return np.where(self.arr(), context, fill)

    def _same_m(self, other: PromptState) -> None:
        if self.m != other.m:
            raise ValueError("prompts must range over the same variables")
