# Changelog

## [0.1.0] - 2026-12-12

### Added
- `PredictiveState` and functions on the predictive simplex: Fisher–Rao distance via the square-root
  sphere embedding, Bhattacharyya, Hellinger, KL, entropy, leap operator `temper`, sampling.
- `Partition`: canonical labels, refinement order, `meet` / `join`, `split` / `split_off` / `merge`,
  `project`, variation of information, mutual information, NMI.
- `PromptState`: inclusion lattice of observed context variables, `apply`, and `completeness`.
- `Outcome5`: five separate outcome axes with post-hoc labels (intuition, hallucination, ...).
- `CostLedger`: total resource cost by kind and round, efficiency and net efficiency.
