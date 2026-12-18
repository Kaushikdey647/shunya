"""Portfolio-level risk vetting between summed sleeve targets and live orders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

from .targets import broker_deltas, scale_signed_targets_to_gross_cap


@dataclass
class RiskVetConfig:
    """Limits for :meth:`PortfolioRiskEngine.vet` (``None`` skips that check)."""

    max_gross_fraction_of_equity: Optional[float] = None
    """Gross book ``sum|target|`` capped at this times ``equity_usd``."""

    max_single_name_fraction: Optional[float] = None
    """Cap ``max_i |target_i|`` at this times ``equity_usd`` via a global scalar on targets."""

    buying_power_buffer: float = 0.98
    """Fraction of ``buying_power_usd`` applied to incremental buy notional cap."""

    def __post_init__(self) -> None:
        if not (0.0 < float(self.buying_power_buffer) <= 1.0):
            raise ValueError("buying_power_buffer must be in (0, 1]")


@dataclass
class RiskVetResult:
    """Output of :meth:`PortfolioRiskEngine.vet`."""

    targets_vetted: Dict[str, float]
    targets_raw: Dict[str, float]
    flags: List[str] = field(default_factory=list)
    messages: List[str] = field(default_factory=list)
    gross_before: Optional[float] = None
    gross_after: Optional[float] = None


def _gross(m: Mapping[str, float]) -> float:
    return float(sum(abs(float(v)) for v in m.values()))


class PortfolioRiskEngine:
    """
    USD targets -> vetted USD targets. Checks run in order:

    1. Gross cap at ``max_gross_fraction_of_equity * equity``.
    2. Per-name concentration: scale every target so ``max |t| <= max_single_name_fraction * equity``.
    3. Buying power: scale positive deltas vs ``current_usd`` so their sum fits
       ``buying_power_usd * buying_power_buffer``.
    """

    def __init__(self, config: RiskVetConfig) -> None:
        self._config = config

    def vet(
        self,
        proposed_targets: Mapping[str, float],
        *,
        current_usd: Mapping[str, float],
        equity_usd: float,
        universe: Optional[Sequence[str]] = None,
        buying_power_usd: Optional[float] = None,
    ) -> RiskVetResult:
        """Vet ``proposed_targets`` (USD notionals) into ``targets_vetted``."""
        cfg = self._config
        flags: List[str] = []
        messages: List[str] = []

        raw = {str(k): float(v) for k, v in proposed_targets.items()}
        uni = [str(s) for s in universe] if universe is not None else sorted({*raw, *map(str, current_usd)})
        t = {k: raw.get(k, 0.0) for k in uni} | raw
        gross0 = _gross(t)
        eq = float(equity_usd)
        if eq <= 0.0 and (cfg.max_gross_fraction_of_equity or cfg.max_single_name_fraction):
            messages.append("equity_non_positive:skipping_fraction_caps")

        if cfg.max_gross_fraction_of_equity is not None and eq > 0:
            before = _gross(t)
            t = scale_signed_targets_to_gross_cap(t, float(cfg.max_gross_fraction_of_equity) * eq)
            if _gross(t) < before - 1e-9:
                flags.append("gross_cap")
                messages.append(f"gross_cap:{before:.2f}->{_gross(t):.2f}")

        if cfg.max_single_name_fraction is not None and eq > 0:
            cap = float(cfg.max_single_name_fraction) * eq
            m = max((abs(v) for v in t.values()), default=0.0)
            if m > cap > 0:
                k = cap / m
                t = {s: v * k for s, v in t.items()}
                flags.append("single_name")
                messages.append(f"single_name_scale:k={k:.6f}")

        if buying_power_usd is not None:
            bp = float(buying_power_usd) * float(cfg.buying_power_buffer)
            deltas = broker_deltas(t, current_usd, uni)
            pos_sum = sum(max(0.0, float(d)) for d in deltas.values())
            if bp > 0 and pos_sum > bp + 1e-9:
                k = bp / pos_sum
                for sym in uni:
                    cur = float(current_usd.get(sym, 0.0))
                    d = t.get(sym, 0.0) - cur
                    if d > 0:
                        t[sym] = cur + d * k
                flags.append("buying_power")
                messages.append(f"buying_power_scale:k={k:.6f}")

        return RiskVetResult(
            targets_vetted=t,
            targets_raw=raw,
            flags=flags,
            messages=messages,
            gross_before=gross0,
            gross_after=_gross(t),
        )
