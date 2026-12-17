# epistemic-space

[![PyPI](https://img.shields.io/pypi/v/epistemic-space)](https://pypi.org/project/epistemic-space/) [![Python](https://img.shields.io/pypi/pyversions/epistemic-space)](https://pypi.org/project/epistemic-space/) [![CI](https://github.com/CHML-real/epistemic-space/actions/workflows/ci.yml/badge.svg)](https://github.com/CHML-real/epistemic-space/actions/workflows/ci.yml) [![License: CHML Restricted](https://img.shields.io/badge/license-CHML%20Restricted-red.svg)](LICENSE)

Epistemic state spaces for generative models, with exact metrics and lattice operations.

`epistemic-space` (import name `epispace`) gives typed objects for the spaces in which a generative model's
answers, ontologies and prompts live, so that intuition, hallucination, prompt incompleteness and ontology
mismatch can be measured separately instead of being collapsed into one score.

| Space | Object | Structure |
| --- | --- | --- |
| Predictive simplex Δ^{K−1} | `PredictiveState` | Fisher–Rao distance, Hellinger, KL, entropy, leap operator `temper` |
| Partition lattice of ontologies | `Partition` | refinement order, `meet` / `join`, `split` / `merge`, variation of information (VI), NMI |
| Prompt information lattice | `PromptState` | inclusion order, `meet` / `join`, `completeness` |
| Answer outcomes | `Outcome5` | truth, grounding, novelty, confidence, utility, post-hoc labels |
| Resource use | `CostLedger` | total cost by kind and round, efficiency, net efficiency |

## Install

```bash
python -m pip install epistemic-space          # NumPy only
python -m pip install "epistemic-space[check]"  # cross-check against clusim
```

From a checkout, `python -m pip install ".[dev]"` adds the development and cross-check tests.

## Quick start

```python
import numpy as np
from epispace import PredictiveState, Partition, PromptState, Outcome5, CostLedger, completeness

p = PredictiveState.from_logits(np.array([2.0, 0.5, -1.0]))
q = p.temper(3.0)                    # a wider generative leap
print(p.fisher_rao(q))               # geodesic distance on the simplex

coarse = Partition.from_blocks([[0, 1], [2]])   # ontology that cannot tell 0 from 1
print(coarse.project(p.probs))                   # what that ontology can express
print(coarse.vi(Partition.identity(3)))          # distance to the finest ontology

o = Outcome5.build(truth=[1, 0], grounding=[0.8, 0.1], novelty=[1, 1], confidence=[0.4, 0.9])
print(o.labels())                    # ['intuition' 'hallucination']

cost = CostLedger(unit="tokens")
cost.record("generate", 1200, 1.0)
cost.record("verify", 300, 1.0)
print(cost.efficiency(validated_novel=3))
```

## Mathematical notes

- The square-root map `p ↦ √p` sends the simplex onto the positive orthant of the unit sphere. Under it the
  Fisher–Rao distance is twice the great-circle angle: `d_FR(p, q) = 2 arccos Σ √(p_y q_y)`.
- Predictive distances and KL require matching answer axes and support broadcasting on batch axes.
  KL is infinite if the second distribution excludes an answer assigned positive mass by the first.
  Temperature preserves zero-probability answers; `tau=1` leaves the normalized distribution unchanged.
- `Partition` stores canonical labels, so equal partitions compare equal. `meet` is the coarsest common
  refinement and `join` the finest common coarsening; the test suite checks the lattice laws exhaustively on
  all 15 partitions of 4 atoms.
- VI is reported in nats (Meilă, 2007). clusim reports bits; divide by ln 2 to compare.
- `completeness` returns the share of *reducible* uncertainty a prompt removes. A complete prompt still leaves
  the world's own uncertainty, so completeness is not truth.
- `Outcome5.labels()` applies a post-verification label using truth, novelty and confidence. Its default
  hallucination label requires a false answer with confidence at least 0.5. Error attribution and threshold
  calibration are separate tasks.

## Related packages

| Package | Role |
| --- | --- |
| **epistemic-space** (this package) | shared types: predictive simplex, partition lattice, prompt lattice, five-axis outcome, cost ledger |
| [kledger](https://pypi.org/project/kledger/) | two-store knowledge ledger with an append-only event log |
| [epistemic-gate](https://pypi.org/project/epistemic-gate/) | validity gate, efficiency frontier and ontology gate on a MAPIE backend |
| [duens](https://pypi.org/project/duens/) | dual ensembles, error-correlation estimates and minority hypotheses |
| [leapsim](https://pypi.org/project/leapsim/) | simulation testbed built on the four packages above |
| [leapsim-bench](https://github.com/CHML-real/leapsim-bench) | benchmark runs; results also on [Hugging Face](https://huggingface.co/datasets/CHML-real/leapsim-bench) |

## 한국어 요약

생성 모델의 답·온톨로지·프롬프트가 놓이는 공간을 정확한 거리와 격자 연산을 가진 객체로 제공한다.
예측 단체(Fisher–Rao), 온톨로지 분할 격자(VI), 프롬프트 정보 격자(완전성), 다섯 축 결과(진리·근거성·신규성·확신·효용),
총비용 장부로 이루어진다. 직관적 지식 연구 프로그램의 시뮬레이션 패키지(`kledger`, `leapsim` 등)가 공통으로 쓰는 핵심 타입이다.

## Contributors

- 이채문 (Chaemun Lee) — [CHML-real](https://github.com/CHML-real), author
- Claude (Anthropic) — co-author

## License

CHML Restricted License (Korea Exclusion) v1.0 — see [LICENSE](LICENSE).
Use by nationals and legal entities of the Republic of Korea is not permitted, except for the author, Chaemun Lee (이채문).
Versions released before 2026-12-17 remain under the MIT License.
