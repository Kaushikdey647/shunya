"""Validated cost and constraint settings for :class:`~shunya.algorithm.finbt.FinBT`."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

from pydantic import ConfigDict

from ..enums import BreachMode


@dataclass(frozen=True)
class CostModel:
    """
    Per-trade costs. ``commission`` is a fraction of traded value; ``slippage_frac`` moves the
    auction fill adversely (``0.0002`` = 2 bps): buys at ``price * (1 + s)`` capped at the day's high,
    sells at ``price * (1 - s)`` floored at the low.

    ``impact_frac`` adds square-root market impact to the slippage:
    ``impact_frac * sqrt(order value / day's dollar volume)``. ``0.02`` (about one day of volatility)
    costs 20 bps for an order of 1% of the volume and 2 bps for 0.01%.

    ``borrow_rate`` is the yearly fee on the value of short positions (``0.005`` = 0.5%), charged per calendar
    day held overnight.

    ``regulatory_fees`` charges the SEC and FINRA fees in force on each trade date to sells
    (see :mod:`~shunya.algorithm.regulatory_fees`).
    """

    __pydantic_config__: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    commission: float = 0.0
    slippage_frac: float = 0.0
    impact_frac: float = 0.0
    borrow_rate: float = 0.0
    regulatory_fees: bool = True

    def __post_init__(self) -> None:
        if self.commission < 0:
            raise ValueError("commission must be non-negative")
        if self.slippage_frac < 0:
            raise ValueError("slippage_frac must be non-negative")
        if self.impact_frac < 0:
            raise ValueError("impact_frac must be non-negative")
        if self.borrow_rate < 0:
            raise ValueError("borrow_rate must be non-negative")

    def scaled(self, multiplier: float) -> CostModel:
        """Commission, slippage, impact and borrow fee times ``multiplier`` (regulatory fees are known, not estimated)."""
        return replace(
            self,
            commission=self.commission * multiplier,
            slippage_frac=self.slippage_frac * multiplier,
            impact_frac=self.impact_frac * multiplier,
            borrow_rate=self.borrow_rate * multiplier,
        )


DEFAULT_COST_MODEL = CostModel()
# Alpaca charges no commission on US stocks. 2 bps of slippage plus impact is an assumption, not a quote:
# compare it with ``slippage_bps`` on reconciled live runs. Alpaca lends easy-to-borrow shares for free; 0.5% a year
# allows for names that were harder to borrow in the past, which no data source records.
ALPACA_COST_MODEL = CostModel(slippage_frac=0.0002, impact_frac=0.02, borrow_rate=0.005)


def _check_frac(name: str, value: float | None, hi: float) -> None:
    if value is not None and not (0.0 < float(value) <= hi):
        raise ValueError(f"{name} must be in (0, {hi:g}]")


@dataclass(frozen=True)
class ConstraintsConfig:
    """
    Post-signal portfolio constraints; ``None`` disables a constraint.

    Group caps use ``group_column`` labels. ``group_gross_cap_mode`` governs the group gross
    cap; ``constraints_mode`` governs the group net cap, turnover budget and ADV cap.
    """

    __pydantic_config__: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    group_gross_cap_fraction: float | None = None
    group_gross_cap_mode: BreachMode = BreachMode.RESCALE
    group_column: str = "Sector"
    group_net_cap_fraction: float | None = None
    turnover_budget_fraction: float | None = None
    adv_participation_fraction: float | None = None
    constraints_mode: BreachMode = BreachMode.RESCALE

    def __post_init__(self) -> None:
        object.__setattr__(self, "group_gross_cap_mode", BreachMode(self.group_gross_cap_mode))
        object.__setattr__(self, "constraints_mode", BreachMode(self.constraints_mode))
        _check_frac("group_gross_cap_fraction", self.group_gross_cap_fraction, 1.0)
        _check_frac("group_net_cap_fraction", self.group_net_cap_fraction, 1.0)
        _check_frac("turnover_budget_fraction", self.turnover_budget_fraction, 2.0)
        _check_frac("adv_participation_fraction", self.adv_participation_fraction, 1.0)

    @property
    def group_caps_on(self) -> bool:
        """True when a group gross or group net cap is set (group labels are then required)."""
        return self.group_gross_cap_fraction is not None or self.group_net_cap_fraction is not None

    @property
    def breach_modes(self) -> tuple[BreachMode, BreachMode, BreachMode, BreachMode]:
        """Modes in simulator breach-column order: group gross, group net, turnover, ADV."""
        m = self.constraints_mode
        return (self.group_gross_cap_mode, m, m, m)


DEFAULT_CONSTRAINTS = ConstraintsConfig()
