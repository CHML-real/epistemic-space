"""O: the lattice of partitions (ontologies) of a finite hypothesis set.

Order: a <= b ("a refines b") when every block of a lies inside a block of b.
meet (a ^ b) = coarsest common refinement; join (a v b) = finest common
coarsening. Metric: variation of information (Meila, 2007),
VI(a, b) = H(a | b) + H(b | a), in nats.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["Partition", "variation_of_information", "mutual_information", "nmi"]


def _canon(labels: ArrayLike) -> tuple[int, ...]:
    """Relabel blocks 0..n-1 in order of first appearance (canonical form)."""
    seen: dict[int, int] = {}
    out = []
    for x in np.asarray(labels).tolist():
        if x not in seen:
            seen[x] = len(seen)
        out.append(seen[x])
    return tuple(out)


@dataclass(frozen=True)
class Partition:
    """A partition of atoms 0..k-1, stored as canonical block labels."""

    labels: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "labels", _canon(self.labels))

    # ------------------------------------------------------------ builders
    @classmethod
    def identity(cls, k: int) -> Partition:
        """Finest partition (bottom of the lattice): every atom alone."""
        return cls(tuple(range(k)))

    @classmethod
    def single(cls, k: int) -> Partition:
        """Coarsest partition (top of the lattice): one block."""
        return cls((0,) * k)

    @classmethod
    def from_blocks(cls, blocks: Sequence[Sequence[int]], k: int | None = None) -> Partition:
        k = k if k is not None else 1 + max(a for b in blocks for a in b)
        lab = [-1] * k
        for g, b in enumerate(blocks):
            for a in b:
                if lab[a] != -1:
                    raise ValueError(f"atom {a} appears in two blocks")
                lab[a] = g
        if -1 in lab:
            raise ValueError("every atom must belong to a block")
        return cls(tuple(lab))

    @classmethod
    def random_pairs(cls, k: int, rng: np.random.Generator, frac: float = 1.0) -> Partition:
        """Merge a fraction of atoms into random pairs (a coarser ontology)."""
        perm = rng.permutation(k)
        n_merge = int(frac * k) // 2 * 2
        lab = np.arange(k)
        for i in range(0, n_merge, 2):
            lab[perm[i + 1]] = lab[perm[i]]
        return cls(tuple(lab.tolist()))

    # ---------------------------------------------------------- inspection
    @property
    def k(self) -> int:
        return len(self.labels)

    @property
    def n_blocks(self) -> int:
        return len(set(self.labels))

    def arr(self) -> NDArray[np.int64]:
        return np.asarray(self.labels, dtype=np.int64)

    def blocks(self) -> list[tuple[int, ...]]:
        out: dict[int, list[int]] = {}
        for a, g in enumerate(self.labels):
            out.setdefault(g, []).append(a)
        return [tuple(v) for v in out.values()]

    def members(self, g: int) -> NDArray[np.int64]:
        return np.flatnonzero(self.arr() == g)

    def block_of(self, atom: int) -> int:
        return self.labels[atom]

    # ----------------------------------------------------------- operations
    def split(self, g: int) -> Partition:
        """Refine: every atom of block g becomes its own block."""
        lab = self.arr().copy()
        nxt = int(lab.max()) + 1
        for j, a in enumerate(self.members(g)):
            if j:
                lab[a] = nxt
                nxt += 1
        return Partition(tuple(lab.tolist()))

    def split_off(self, atoms: Sequence[int]) -> Partition:
        """Refine: move the given atoms (all from one block) into a new block."""
        lab = self.arr().copy()
        gs = {int(lab[a]) for a in atoms}
        if len(gs) != 1:
            raise ValueError("atoms must come from a single block")
        lab[list(atoms)] = int(lab.max()) + 1
        return Partition(tuple(lab.tolist()))

    def merge(self, g1: int, g2: int) -> Partition:
        """Coarsen: union of blocks g1 and g2."""
        lab = self.arr().copy()
        lab[lab == g2] = g1
        return Partition(tuple(lab.tolist()))

    def project(self, p: ArrayLike) -> NDArray[np.float64]:
        """Push a distribution over atoms through the ontology and spread each
        block's mass uniformly over its members (members are indistinguishable)."""
        pa = np.asarray(p, dtype=float)
        lab = self.arr()
        out = np.zeros_like(pa)
        for g in np.unique(lab):
            idx = lab == g
            out[..., idx] = pa[..., idx].sum(axis=-1, keepdims=True) / idx.sum()
        return out

    # -------------------------------------------------------------- lattice
    def refines(self, other: Partition) -> bool:
        """self <= other: each block of self lies inside a block of other."""
        self._same_k(other)
        m: dict[int, int] = {}
        for a, b in zip(self.labels, other.labels, strict=True):
            if m.setdefault(a, b) != b:
                return False
        return True

    def meet(self, other: Partition) -> Partition:
        """Coarsest common refinement."""
        self._same_k(other)
        return Partition(tuple(hash((a, b)) for a, b in zip(self.labels, other.labels, strict=True)))

    def join(self, other: Partition) -> Partition:
        """Finest common coarsening (connected components of shared blocks)."""
        self._same_k(other)
        parent = list(range(self.k))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for lab in (self.labels, other.labels):
            first: dict[int, int] = {}
            for a, g in enumerate(lab):
                if g in first:
                    ra, rb = find(a), find(first[g])
                    if ra != rb:
                        parent[ra] = rb
                else:
                    first[g] = a
        return Partition(tuple(find(a) for a in range(self.k)))

    def __le__(self, other: Partition) -> bool:
        return self.refines(other)

    def vi(self, other: Partition) -> float:
        return variation_of_information(self, other)

    def _same_k(self, other: Partition) -> None:
        if self.k != other.k:
            raise ValueError("partitions must cover the same atoms")


def _joint(a: Partition, b: Partition) -> tuple[NDArray, NDArray, NDArray]:
    a._same_k(b)
    la, lb = a.arr(), b.arr()
    n = len(la)
    j = np.zeros((la.max() + 1, lb.max() + 1))
    np.add.at(j, (la, lb), 1.0)
    j /= n
    return j, j.sum(1), j.sum(0)


def mutual_information(a: Partition, b: Partition) -> float:
    j, pa, pb = _joint(a, b)
    nz = j > 0
    return float(np.sum(j[nz] * np.log(j[nz] / np.outer(pa, pb)[nz])))


def _h(p: NDArray) -> float:
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def variation_of_information(a: Partition, b: Partition) -> float:
    """VI(a,b) = H(a) + H(b) - 2 I(a;b) >= 0, a metric on the lattice (nats)."""
    j, pa, pb = _joint(a, b)
    return max(0.0, _h(pa) + _h(pb) - 2.0 * mutual_information(a, b))


def nmi(a: Partition, b: Partition) -> float:
    """Normalised mutual information I / sqrt(H(a) H(b)); 1 if both trivial."""
    _, pa, pb = _joint(a, b)
    ha, hb = _h(pa), _h(pb)
    if ha == 0 or hb == 0:
        return 1.0 if ha == hb else 0.0
    return mutual_information(a, b) / np.sqrt(ha * hb)
