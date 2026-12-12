"""Five-axis outcome of a generated answer.

The axes are recorded separately and never collapsed into one score:
truth, grounding, novelty, confidence, utility. Intuition and hallucination
are *post-hoc* labels of the same generative leap, assigned after
verification.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["Outcome5", "LABELS"]

LABELS = ("intuition", "hallucination", "grounded_known", "unconfident_error", "other")


def _vec(x: ArrayLike) -> NDArray[np.float64]:
    values = np.atleast_1d(np.asarray(x, dtype=float))
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("outcome axes must be one-dimensional and finite")
    return values


@dataclass
class Outcome5:
    """Per-answer arrays of equal length n.

    truth      : 1 if the answer matches the world (verified), else 0
    grounding  : support for the answer from visible evidence, in [0, 1]
    novelty    : 1 if the answer lies outside the known store, else 0
    confidence : the generator's own probability for the answer, in [0, 1]
    utility    : task value; default truth * (1 + novelty_bonus * novelty)
    """

    truth: NDArray[np.float64]
    grounding: NDArray[np.float64]
    novelty: NDArray[np.float64]
    confidence: NDArray[np.float64]
    utility: NDArray[np.float64]

    def __post_init__(self) -> None:
        for f in ("truth", "grounding", "novelty", "confidence", "utility"):
            setattr(self, f, _vec(getattr(self, f)))
        n = len(self.truth)
        if any(len(getattr(self, f)) != n for f in ("grounding", "novelty", "confidence", "utility")):
            raise ValueError("all five axes need the same length")
        for f in ("grounding", "confidence"):
            v = getattr(self, f)
            if np.any((v < 0) | (v > 1)):
                raise ValueError(f"{f} must lie in [0, 1]")
        for f in ("truth", "novelty"):
            if not np.all(np.isin(getattr(self, f), (0.0, 1.0))):
                raise ValueError(f"{f} must be 0 or 1")

    @classmethod
    def build(cls, truth: ArrayLike, grounding: ArrayLike, novelty: ArrayLike,
              confidence: ArrayLike, novelty_bonus: float = 1.0) -> Outcome5:
        t, nv = _vec(truth), _vec(novelty)
        return cls(t, _vec(grounding), nv, _vec(confidence), t * (1.0 + novelty_bonus * nv))

    def __len__(self) -> int:
        return len(self.truth)

    def labels(self, conf_threshold: float = 0.5) -> NDArray[np.str_]:
        """Classify verified outcomes using truth, novelty and confidence.

        A false answer meets the hallucination label at or above conf_threshold.
        The label does not identify the source of the error.
        """
        if not 0 <= conf_threshold <= 1:
            raise ValueError("conf_threshold must lie in [0, 1]")
        out = np.full(len(self), "other", dtype=object)
        conf = self.confidence >= conf_threshold
        t, nv = self.truth > 0, self.novelty > 0
        out[t & nv] = "intuition"
        out[t & ~nv] = "grounded_known"
        out[~t & conf] = "hallucination"
        out[~t & ~conf] = "unconfident_error"
        return out.astype(str)

    def rates(self, conf_threshold: float = 0.5) -> dict[str, float]:
        lab = self.labels(conf_threshold)
        return {k: float(np.mean(lab == k)) for k in LABELS}

    def axis_correlation(self) -> NDArray[np.float64]:
        """5x5 correlation matrix of the axes (order: truth, grounding,
        novelty, confidence, utility). Constant axes give nan."""
        m = np.vstack([self.truth, self.grounding, self.novelty, self.confidence, self.utility])
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(np.corrcoef(m), dtype=float)

    def subset(self, mask: ArrayLike) -> Outcome5:
        k = np.asarray(mask)
        return Outcome5(self.truth[k], self.grounding[k], self.novelty[k],
                        self.confidence[k], self.utility[k])

    def to_dict(self) -> dict[str, list[float]]:
        return {k: v.tolist() for k, v in asdict(self).items()}
