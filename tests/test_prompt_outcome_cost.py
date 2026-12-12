import numpy as np
import pytest

from epispace import CostLedger, Outcome5, PromptState, completeness


def test_completeness_bounds_and_world_floor():
    hp = np.log(10)
    assert completeness(hp, hp, 0.5) == pytest.approx(0.0)
    assert completeness(hp, 0.5, 0.5) == pytest.approx(1.0)
    assert completeness(hp, 1.0, 0.5) == pytest.approx((hp - 1.0) / (hp - 0.5))
    assert completeness(hp, hp, hp) == pytest.approx(1.0)       # nothing reducible


def test_prompt_lattice():
    a = PromptState((True, False, True, False))
    b = PromptState((True, True, False, False))
    assert a.join(b).refines(a) and a.join(b).refines(b)
    assert a.refines(a.meet(b)) and b.refines(a.meet(b))
    assert PromptState.full(4).refines(a) and a.refines(PromptState.empty(4))
    assert np.allclose(a.apply([1, 1, 0, 1]), [1, 0.5, 0, 0.5])
    with pytest.raises(ValueError):
        a.meet(PromptState.full(3))


def test_outcome_labels_and_validation():
    o = Outcome5.build(truth=[1, 1, 0, 0], grounding=[0.9, 0.2, 0.1, 0.4],
                       novelty=[1, 0, 1, 0], confidence=[0.3, 0.8, 0.9, 0.1])
    assert list(o.labels(0.5)) == ["intuition", "grounded_known", "hallucination", "unconfident_error"]
    assert o.utility.tolist() == [2.0, 1.0, 0.0, 0.0]
    assert sum(o.rates().values()) == pytest.approx(1.0)
    assert o.axis_correlation().shape == (5, 5)
    assert len(o.subset([True, False, True, False])) == 2
    with pytest.raises(ValueError):
        Outcome5.build([1], [1.5], [0], [0.5])
    with pytest.raises(ValueError):
        Outcome5.build([1, 0], [0.5], [0], [0.5])
    with pytest.raises(ValueError):
        Outcome5.build([0.5], [0.5], [0], [0.5])


def test_cost_ledger():
    c = CostLedger(unit="tokens")
    c.record("generate", 1000, 0.2, rnd=0)
    c.record("verify", 50, 1.0, rnd=0)
    c.record("audit", 10, 3.0, rnd=1)
    assert c.total == pytest.approx(280.0)
    assert c.by_kind() == {"generate": 200.0, "verify": 50.0, "audit": 30.0}
    assert c.by_round() == {0: 250.0, 1: 30.0}
    assert c.efficiency(28) == pytest.approx(0.1)
    assert c.net_efficiency(28, 14) == pytest.approx(0.05)
    assert CostLedger().efficiency(5) == 0.0
    with pytest.raises(ValueError):
        c.record("x", -1)


def test_completeness_keeps_small_reducible_uncertainty_and_rejects_invalid_values():
    assert completeness(5e-13, 5e-13, 0) == 0
    assert completeness(5e-13, 2.5e-13, 0) == 0.5
    assert np.array_equal(completeness(1, [1, 0.5, 0], 0), [0, 0.5, 1])
    for values in ((np.nan, 0, 0), (1, np.inf, 0), (1, 0, 2), (1, -0.1, 0)):
        with pytest.raises(ValueError):
            completeness(*values)
    with pytest.raises(ValueError):
        PromptState.full(3).apply([1])


def test_malformed_outcomes_and_costs_are_rejected():
    with pytest.raises(ValueError, match="one-dimensional"):
        Outcome5.build([[1, 0]], [[0.3, 0.3]], [[1, 0]], [[0.8, 0.9]])
    with pytest.raises(ValueError, match="finite"):
        Outcome5.build([0], [0.1], [1], [np.nan])
    outcome = Outcome5.build([0], [0.1], [1], [0.5])
    assert outcome.labels().tolist() == ["hallucination"]
    with pytest.raises(ValueError):
        outcome.labels(np.nan)

    ledger = CostLedger()
    for quantity, price in ((np.nan, 1), (1, np.inf), (1e308, 1e308)):
        with pytest.raises(ValueError):
            ledger.record("generate", quantity, price)
    assert len(ledger) == 0
