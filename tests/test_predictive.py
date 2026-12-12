import numpy as np
import pytest

from epispace import PredictiveState, bhattacharyya, entropy, fisher_rao, hellinger, kl, sqrt_embed, temper

RNG = np.random.default_rng(0)


def _dirichlet(n, k=7):
    return RNG.dirichlet(np.ones(k), n)


def test_fisher_rao_is_a_metric():
    P = _dirichlet(300)
    p, q, r = P[:100], P[100:200], P[200:]
    assert np.allclose(fisher_rao(p, p), 0.0, atol=1e-6)
    assert np.allclose(fisher_rao(p, q), fisher_rao(q, p))
    assert np.all(fisher_rao(p, r) <= fisher_rao(p, q) + fisher_rao(q, r) + 1e-9)
    assert np.all((fisher_rao(p, q) >= 0) & (fisher_rao(p, q) <= np.pi + 1e-12))


def test_sphere_embedding_and_angle():
    p, q = _dirichlet(2)
    assert np.linalg.norm(sqrt_embed(p)) == pytest.approx(1.0)
    angle = np.arccos(np.dot(sqrt_embed(p), sqrt_embed(q)))
    assert fisher_rao(p, q) == pytest.approx(2 * angle)
    e = np.eye(4)
    assert fisher_rao(e[0], e[1]) == pytest.approx(np.pi)       # orthogonal = maximal


def test_hellinger_bhattacharyya_relation():
    p, q = _dirichlet(2)
    assert hellinger(p, q) ** 2 == pytest.approx(1 - bhattacharyya(p, q))
    assert 0 <= hellinger(p, q) <= 1


def test_kl_nonnegative_and_zero_on_diagonal():
    P = _dirichlet(50)
    Q = _dirichlet(50)
    assert np.all(kl(P, Q) >= -1e-12)
    assert np.allclose(kl(P, P), 0, atol=1e-10)


def test_temper_identity_and_entropy_monotone():
    p = np.array([0.6, 0.25, 0.1, 0.05])
    assert np.allclose(temper(p, 1.0), p)
    hs = [float(entropy(temper(p, t))) for t in (0.25, 0.5, 1, 2, 4, 16)]
    assert all(a < b for a, b in zip(hs, hs[1:], strict=False))
    assert entropy(temper(p, 1e4)) == pytest.approx(np.log(4), abs=1e-3)
    with pytest.raises(ValueError):
        temper(p, 0.0)


def test_predictive_state_api_and_sampling():
    s = PredictiveState.from_logits(np.array([[2.0, 0.0, -1.0], [0.0, 0.0, 0.0]]))
    assert s.k == 3 and np.allclose(s.probs.sum(1), 1)
    assert s.prob_of(np.array([0, 1])).shape == (2,)
    rng = np.random.default_rng(1)
    big = PredictiveState(np.tile([0.7, 0.2, 0.1], (20000, 1)))
    y = big.sample(rng)
    assert abs(np.mean(y == 0) - 0.7) < 0.015
    y_wide = big.sample(rng, tau=50.0)
    assert abs(np.mean(y_wide == 0) - 1 / 3) < 0.03


def test_normalize_rejects_zero_mass():
    with pytest.raises(ValueError):
        PredictiveState(np.zeros(3))


def test_boundary_support_and_exact_entropy():
    p = np.array([1 - 1e-15, 1e-15, 0.0])
    assert np.array_equal(temper(p, 1.0), PredictiveState(p).probs)
    assert temper(p, 1000.0)[2] == 0.0
    assert temper([1, 0], 1000.0).tolist() == [1.0, 0.0]
    assert np.isfinite(temper(p, 1e-310)).all()
    assert entropy(p) == pytest.approx(-np.dot(p[:2], np.log(p[:2])), rel=1e-10, abs=0)
    assert np.isposinf(kl([1, 0], [0, 1]))
    assert kl([1 - 5e-13, 5e-13], [1 - 1e-13, 1e-13]) > 0
    for tau in (np.nan, np.inf):
        with pytest.raises(ValueError):
            temper(p, tau)


@pytest.mark.parametrize("metric", [bhattacharyya, fisher_rao, hellinger, kl])
def test_answer_axes_must_match(metric):
    with pytest.raises(ValueError, match="same number of answers"):
        metric([0.6, 0.4], [1.0])
    assert metric([[0.6, 0.4]], [0.5, 0.5]).shape == (1,)


def test_distances_resolve_small_changes():
    p = np.array([0.23, 0.33, 0.44])
    q = p + [1e-10, -1e-10, 0.0]
    for distance in (fisher_rao, hellinger):
        assert distance(p, p) == 0
        assert distance(p, q) > 0
    assert kl([0.5, 0.5], [0.5 + 1e-10, 0.5 - 1e-10]) == pytest.approx(2e-20, rel=1e-6, abs=0)


def test_predictive_multiaxis_batches_and_finite_input():
    p = np.eye(3)[np.array([[0, 1, 2, 0], [2, 1, 0, 2]])]
    state = PredictiveState(p)
    indices = p.argmax(axis=-1)
    assert np.array_equal(state.prob_of(indices), np.ones((2, 4)))
    assert np.array_equal(state.prob_of(0), p[..., 0])
    assert np.array_equal(state.sample(np.random.default_rng(0), tau=10), indices)
    assert state.sample(np.random.default_rng(0)).dtype == np.int64
    assert not state.probs.flags.writeable
    assert np.array_equal(PredictiveState([1e308, 1e308]).probs, [0.5, 0.5])
    assert np.array_equal(PredictiveState.from_logits([0, -np.inf]).probs, [1, 0])
    for bad in ([np.nan, 1], [np.inf, 1], []):
        with pytest.raises(ValueError):
            PredictiveState(bad)
