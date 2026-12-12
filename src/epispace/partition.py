"""O: the lattice of partitions (ontologies) of a finite hypothesis set.

Order: a <= b ("a refines b") when every block of a lies inside a block of b.
meet (a ^ b) = coarsest common refinement; join (a v b) = finest common
coarsening. Metric: variation of information (Meila, 2007),
VI(a, b) = H(a | b) + H(b | a), in nats.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from operator import index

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


@dataclass(frozen=True, eq=False)
class Partition:
    """A partition of atoms 0..k-1, stored as canonical block labels."""

    labels: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "labels", _canon(self.labels))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Partition):
            return self.labels == other.labels
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.labels)

    # ------------------------------------------------------------ builders
    @classmethod
    def identity(cls, k: int) -> Partition:
        """Finest partition (bottom of the lattice): every atom alone."""
        if k < 0:
            raise ValueError("atom count must be non-negative")
        return cls(tuple(range(k)))

    @classmethod
    def single(cls, k: int) -> Partition:
        """Coarsest partition (top of the lattice): one block."""
        if k < 0:
            raise ValueError("atom count must be non-negative")
        return cls((0,) * k)

    @classmethod
    def from_blocks(cls, blocks: Sequence[Sequence[int]], k: int | None = None) -> Partition:
        k = k if k is not None else 1 + max((index(a) for b in blocks for a in b), default=-1)
        if k < 0:
            raise ValueError("atom count must be non-negative")
        lab = [-1] * k
        for g, block in enumerate(blocks):
            if len(block) == 0:
                raise ValueError("blocks must contain at least one atom")
            for atom in block:
                a = index(atom)
                if not 0 <= a < k:
                    raise ValueError(f"atom {a} is outside the range [0, {k})")
                if lab[a] != -1:
                    raise ValueError(f"atom {a} appears in two blocks")
                lab[a] = g
        if -1 in lab:
            raise ValueError("every atom must belong to a block")
        return cls(tuple(lab))

    @classmethod
    def random_pairs(cls, k: int, rng: np.random.Generator, frac: float = 1.0) -> Partition:
        """Merge a fraction of atoms into random pairs (a coarser ontology)."""
        if k < 0 or not 0 <= frac <= 1:
            raise ValueError("atom count must be non-negative and frac must lie in [0, 1]")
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
        self._check_block(g)
        return np.flatnonzero(self.arr() == g)

    def block_of(self, atom: int) -> int:
        if not 0 <= atom < self.k:
            raise ValueError("atom is outside the partition")
        return self.labels[atom]

    # ----------------------------------------------------------- operations
    def split(self, g: int) -> Partition:
        """Refine: every atom of block g becomes its own block."""
        members = self.members(g)
        lab = self.arr().copy()
        nxt = int(lab.max()) + 1
        lab[members[1:]] = np.arange(nxt, nxt + len(members) - 1)
        return type(self)(tuple(lab.tolist()))

    def split_off(self, atoms: Sequence[int]) -> Partition:
        """Refine: move the given atoms (all from one block) into a new block."""
        lab = self.arr().copy()
        gs = {self.block_of(a) for a in atoms}
        if len(gs) != 1:
            raise ValueError("atoms must come from a single block")
        lab[list(atoms)] = int(lab.max()) + 1
        return type(self)(tuple(lab.tolist()))

    def merge(self, g1: int, g2: int) -> Partition:
        """Coarsen: union of blocks g1 and g2."""
        self._check_block(g1)
        self._check_block(g2)
        lab = self.arr().copy()
        lab[lab == g2] = g1
        return type(self)(tuple(lab.tolist()))

    def project(self, p: ArrayLike) -> NDArray[np.float64]:
        """Push a distribution over atoms through the ontology and spread each
        block's mass uniformly over its members (members are indistinguishable)."""
        pa = np.asarray(p, dtype=float)
        if pa.ndim == 0 or pa.shape[-1] != self.k:
            raise ValueError("distribution must have one value per partition atom")
        if self.k == 0:
            return pa.copy()
        lab = self.arr()
        flat = pa.reshape(-1, self.k)
        sizes = np.bincount(lab)
        masses = np.zeros((len(flat), len(sizes)))
        np.add.at(masses.T, lab, flat.T)
        return (masses[:, lab] / sizes[lab]).reshape(pa.shape)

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
        blocks: dict[tuple[int, int], int] = {}
        pairs = zip(self.labels, other.labels, strict=True)
        labels = tuple(blocks.setdefault(pair, len(blocks)) for pair in pairs)
        return type(self)(labels)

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
        return type(self)(tuple(find(a) for a in range(self.k)))

    def __le__(self, other: Partition) -> bool:
        return self.refines(other)

    def vi(self, other: Partition) -> float:
        return variation_of_information(self, other)

    def _check_block(self, group: int) -> None:
        if not 0 <= group < self.n_blocks:
            raise ValueError("block is outside the partition")

    def _same_k(self, other: Partition) -> None:
        if self.k != other.k:
            raise ValueError("partitions must cover the same atoms")


def _overlaps(a: Partition, b: Partition) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """Counts for observed block pairs and their marginal block sizes."""
    a._same_k(b)
    la, lb = a.arr(), b.arr()
    pairs, counts = np.unique(np.stack((la, lb), axis=-1), axis=0, return_counts=True)
    sa, sb = np.bincount(la), np.bincount(lb)
    return counts, sa[pairs[:, 0]], sb[pairs[:, 1]], sa, sb


def mutual_information(a: Partition, b: Partition) -> float:
    counts, sa, sb, _, _ = _overlaps(a, b)
    return _mi(counts, sa, sb, a.k)


def _mi(counts: NDArray, sa: NDArray, sb: NDArray, k: int) -> float:
    if k == 0:
        return 0.0
    weights = counts / k
    ratio = (counts / sa) / (sb / k)
    return max(0.0, float(np.sum(weights * np.log(ratio))))


def _h(p: NDArray) -> float:
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def variation_of_information(a: Partition, b: Partition) -> float:
    """VI(a,b) = H(a) + H(b) - 2 I(a;b) >= 0, a metric on the lattice (nats)."""
    counts, sa, sb, _, _ = _overlaps(a, b)
    if a.k == 0:
        return 0.0
    return float(np.sum((counts / a.k) * (np.log(sa / counts) + np.log(sb / counts))))


def nmi(a: Partition, b: Partition) -> float:
    """Normalised mutual information I / sqrt(H(a) H(b)); 1 if both trivial."""
    counts, sa, sb, size_a, size_b = _overlaps(a, b)
    if a.k == 0:
        return 1.0
    pa, pb = size_a / a.k, size_b / b.k
    ha, hb = _h(pa), _h(pb)
    if ha == 0 or hb == 0:
        return 1.0 if ha == hb else 0.0
    return min(1.0, _mi(counts, sa, sb, a.k) / np.sqrt(ha * hb))
