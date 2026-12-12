"""Total resource cost ledger, for the efficiency boundary.

Efficiency is validated novel knowledge per *total* cost (generation,
verification, audit, calibration, ...), not per token or per output.
Units are user-defined (tokens, seconds, joules, currency) but must be
consistent within one ledger.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

__all__ = ["CostLedger"]


@dataclass
class CostLedger:
    unit: str = "unit"
    _items: list[tuple[str, float, float, int]] = field(default_factory=list)  # (kind, qty, price, round)

    def record(self, kind: str, quantity: float, unit_cost: float = 1.0, rnd: int = 0) -> float:
        if quantity < 0 or unit_cost < 0:
            raise ValueError("quantity and unit_cost must be non-negative")
        self._items.append((kind, float(quantity), float(unit_cost), int(rnd)))
        return quantity * unit_cost

    @property
    def total(self) -> float:
        return sum(q * c for _, q, c, _ in self._items)

    def by_kind(self) -> dict[str, float]:
        out: dict[str, float] = defaultdict(float)
        for k, q, c, _ in self._items:
            out[k] += q * c
        return dict(out)

    def by_round(self) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for _, q, c, r in self._items:
            out[r] += q * c
        return dict(sorted(out.items()))

    def efficiency(self, validated_novel: float) -> float:
        """Validated novel knowledge per total cost (0 if nothing spent)."""
        t = self.total
        return validated_novel / t if t > 0 else 0.0

    def net_efficiency(self, validated_novel: float, false_admitted: float,
                       penalty: float = 1.0) -> float:
        """(validated_novel - penalty * false_admitted) / total cost."""
        t = self.total
        return (validated_novel - penalty * false_admitted) / t if t > 0 else 0.0

    def __len__(self) -> int:
        return len(self._items)
