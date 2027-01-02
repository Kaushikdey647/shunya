"""Portfolio-level risk vetting between summed sleeve targets and live orders."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping, Sequence

from .targets import scale_signed_targets_to_gross_cap


@dataclass
class RiskVetConfig:
    """Limits for :meth:`PortfolioRiskEngine.vet` (``None`` skips that check)."""

    max_gross_fraction_of_equity: float | None = None
    """Gross book ``sum|target|`` capped at this times ``equity_usd``."""

    max_single_name_fraction: float | None = None
    """Cap each ``|target_i|`` at this times ``equity_usd``; what it cuts stays in cash."""

    buying_power_buffer: float = 0.98
    """Fraction of ``buying_power_usd`` available for new long and short exposure."""

    def __post_init__(self) -> None:
        if not (0.0 < float(self.buying_power_buffer) <= 1.0):
            raise ValueError("buying_power_buffer must be in (0, 1]")


@dataclass
class RiskVetResult:
    """Output of :meth:`PortfolioRiskEngine.vet`."""

    targets_vetted: dict[str, float]
    targets_raw: dict[str, float]
    flags: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    gross_before: float | None = None
    gross_after: float | None = None


def _gross(m: Mapping[str, float]) -> float:
    return float(sum(abs(float(v)) for v in m.values()))


class PortfolioRiskEngine:
    """
    USD targets -> vetted USD targets. Checks run in order:

    1. Gross cap at ``max_gross_fraction_of_equity * equity``.
    2. Per-name concentration: cut each target to ``max_single_name_fraction * equity``; the others stay as they are.
    3. Buying power: scale new exposure vs ``current_usd``, bought or sold short, so its sum fits
       ``buying_power_usd * buying_power_buffer``. Closing a position needs none.
    """

    def __init__(self, config: RiskVetConfig) -> None:
        self._config = config

    def vet(
        self,
        proposed_targets: Mapping[str, float],
        *,
        current_usd: Mapping[str, float],
        equity_usd: float,
        universe: Sequence[str] | None = None,
        buying_power_usd: float | None = None,
    ) -> RiskVetResult:
        """Vet ``proposed_targets`` (USD notionals) into ``targets_vetted``."""
        cfg = self._config
        flags: list[str] = []
        messages: list[str] = []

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
            over = sorted(s for s, v in t.items() if abs(v) > cap + 1e-9)
            if over and cap > 0:
                t |= {s: cap if t[s] > 0 else -cap for s in over}
                flags.append("single_name")
                messages.append(f"single_name_cap:{cap:.2f}:{','.join(over)}")

        if buying_power_usd is not None:
            bp = float(buying_power_usd) * float(cfg.buying_power_buffer)
            # What stays of a position; a target on the other side of zero keeps nothing.
            kept = {s: float(current_usd.get(s, 0.0)) for s in uni}
            kept = {s: c if c * t.get(s, 0.0) > 0 else 0.0 for s, c in kept.items()}
            new = {s: max(0.0, abs(t.get(s, 0.0)) - abs(c)) for s, c in kept.items()}
            total = sum(new.values())
            if bp > 0 and total > bp + 1e-9:
                k = bp / total
                for sym in uni:
                    if new[sym] > 0:
                        t[sym] = kept[sym] + (t[sym] - kept[sym]) * k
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
