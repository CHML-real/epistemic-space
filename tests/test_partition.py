import itertools

import numpy as np
import pytest

from epispace import Partition, mutual_information, nmi
from epispace import variation_of_information as vi


def _rand(k, rng, frac):
    return Partition.random_pairs(k, rng, frac)


def test_canonical_labels():
    assert Partition((5, 5, 2, 9)).labels == (0, 0, 1, 2)
    assert Partition((1, 0)) == Partition((0, 1))


def test_vi_metric_axioms():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b, c = (_rand(12, rng, f) for f in (0.3, 0.6, 1.0))
        assert vi(a, a) == pytest.approx(0.0, abs=1e-12)
        assert vi(a, b) == pytest.approx(vi(b, a))
        assert vi(a, c) <= vi(a, b) + vi(b, c) + 1e-9
        assert vi(a, b) >= 0


def test_vi_extremes():
    k = 8
    bottom, top = Partition.identity(k), Partition.single(k)
    assert vi(bottom, top) == pytest.approx(np.log(k))
    assert nmi(bottom, bottom) == pytest.approx(1.0)


def test_lattice_order_meet_join():
    rng = np.random.default_rng(1)
    for _ in range(50):
        a, b = _rand(10, rng, 0.8), _rand(10, rng, 0.8)
        m, j = a.meet(b), a.join(b)
        assert m <= a and m <= b and a <= j and b <= j
        assert Partition.identity(10) <= m and j <= Partition.single(10)
        # absorption laws
        assert a.join(a.meet(b)) == a
        assert a.meet(a.join(b)) == a


def test_join_is_transitive_closure():
    a = Partition.from_blocks([[0, 1], [2], [3]])
    b = Partition.from_blocks([[0], [1, 2], [3]])
    assert a.join(b) == Partition.from_blocks([[0, 1, 2], [3]])
    assert a.meet(b) == Partition.identity(4)


def test_split_merge_roundtrip_and_order():
    p = Partition.from_blocks([[0, 1, 2], [3, 4]])
    s = p.split(0)
    assert s <= p and s.n_blocks == 4
    m1 = s.merge(s.block_of(0), s.block_of(1))
    back = m1.merge(m1.block_of(0), m1.block_of(2))
    assert back == p
    q = p.split_off([1])
    assert q.n_blocks == 3 and q <= p
    with pytest.raises(ValueError):
        p.split_off([0, 3])


def test_refinement_lowers_vi_to_identity():
    rng = np.random.default_rng(2)
    p = Partition.random_pairs(16, rng, 1.0)
    fine = Partition.identity(16)
    d = vi(p, fine)
    while p.n_blocks < 16:
        g = next(p.block_of(b[0]) for b in p.blocks() if len(b) > 1)
        p2 = p.split(g)
        assert p2 <= p and vi(p2, fine) < d
        p, d = p2, vi(p2, fine)
    assert d == pytest.approx(0.0, abs=1e-12)


def test_project_preserves_mass_and_blurs_blocks():
    p = Partition.from_blocks([[0, 1], [2]])
    out = p.project(np.array([[0.9, 0.0, 0.1], [0.2, 0.3, 0.5]]))
    assert np.allclose(out.sum(1), 1)
    assert np.allclose(out[:, 0], out[:, 1])


def test_from_blocks_validation():
    with pytest.raises(ValueError):
        Partition.from_blocks([[0, 1], [1, 2]])
    with pytest.raises(ValueError):
        Partition.from_blocks([[0], [2]], k=3)
    with pytest.raises(ValueError):
        Partition.identity(3).vi(Partition.identity(4))


def test_mi_bounds():
    rng = np.random.default_rng(3)
    a, b = _rand(10, rng, 0.6), _rand(10, rng, 0.6)
    assert 0 <= mutual_information(a, b) <= mutual_information(a, a) + 1e-12
    assert 0 <= nmi(a, b) <= 1 + 1e-12


def test_matches_clusim_if_installed():
    clu = pytest.importorskip("clusim.clustering")
    from clusim import sim
    rng = np.random.default_rng(5)
    for _ in range(10):
        a, b = _rand(10, rng, 0.8), _rand(10, rng, 0.6)
        ca = clu.Clustering(elm2clu_dict={i: [g] for i, g in enumerate(a.labels)})
        cb = clu.Clustering(elm2clu_dict={i: [g] for i, g in enumerate(b.labels)})
        assert sim.vi(ca, cb) == pytest.approx(vi(a, b) / np.log(2), rel=1e-6, abs=1e-9)


def test_lattice_exhaustive_small():
    # all partitions of 4 atoms (Bell number 15): meet/join are glb/lub
    parts = {Partition(lab) for lab in itertools.product(range(4), repeat=4)}
    assert len(parts) == 15
    for a, b in itertools.combinations(parts, 2):
        m, j = a.meet(b), a.join(b)
        lower = [c for c in parts if c <= a and c <= b]
        upper = [c for c in parts if a <= c and b <= c]
        assert all(c <= m for c in lower)
        assert all(j <= c for c in upper)


def test_sparse_partition_metrics_and_empty_partition():
    k = 50_000
    fine = Partition.identity(k)
    pairs = Partition(tuple(i // 2 for i in range(k)))
    assert vi(fine, pairs) == pytest.approx(np.log(2))
    assert vi(fine, fine) == 0.0
    assert mutual_information(fine, fine) == pytest.approx(np.log(k))
    assert nmi(fine, fine) == pytest.approx(1.0)
    empty = Partition.from_blocks([])
    assert vi(empty, empty) == 0.0
    assert mutual_information(empty, empty) == 0.0
    assert nmi(empty, empty) == 1.0


def test_partition_validates_indices_and_interoperates_with_subclasses():
    with pytest.raises(ValueError):
        Partition.from_blocks([[0, 1], [-1]], k=3)
    with pytest.raises(ValueError):
        Partition.identity(3).merge(0, 3)
    with pytest.raises(ValueError):
        Partition.identity(3).project([1])

    class DerivedPartition(Partition):
        pass

    fine = Partition.identity(3)
    equivalent = DerivedPartition.identity(3)
    assert fine == equivalent
    assert len({fine, equivalent}) == 1
    assert isinstance(equivalent.join(fine), DerivedPartition)
    assert isinstance(equivalent.meet(fine), DerivedPartition)
