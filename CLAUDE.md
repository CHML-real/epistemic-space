# epistemic-space — working rules

- Package code, docstrings, tests, README, CHANGELOG and commit messages are in English.
  Explanations to the maintainer (채문) are in Korean, short.
- `docs/dev/` is the knowledge base (Korean): design.md, formulas.md, decisions.md.
  Record every design change in decisions.md (date — decision — reason).
- Hard rules:
  - numpy is the only required dependency. Optional backends (clusim) are used only in tests.
  - Every metric keeps its axioms; tests check symmetry, triangle inequality and lattice laws.
  - Partition labels are canonical; results must not depend on block numbering.
  - No probabilistic semantics for scores that are not probabilities.
- Commits are authored by Chaemun Lee; Claude is added only as `Co-authored-by`.
- Release order: commit → push → tag → GitHub Release → TestPyPI → PyPI.
  Bump the version in both pyproject.toml and src/epispace/__init__.py.
