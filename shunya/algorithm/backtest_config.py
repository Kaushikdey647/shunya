"""Validated cost and constraint settings for :class:`~shunya.algorithm.finbt.FinBT`."""

from __future__ import annotations

from dataclasses import dataclass

from ..enums import BreachMode


@dataclass(frozen=True)
class CostModel:
    """
    Per-trade costs. ``commission`` is a fraction of traded value; ``slippage_frac`` moves the
    open fill adversely (``0.0002`` = 2 bps): buys at ``open * (1 + s)`` capped at the high,
    sells at ``open * (1 - s)`` floored at the low.
    """

    commission: float = 0.0
    slippage_frac: float = 0.0

    def __post_init__(self) -> None:
        if self.commission < 0:
            raise ValueError("commission must be non-negative")
        if self.slippage_frac < 0:
            raise ValueError("slippage_frac must be non-negative")


DEFAULT_COST_MODEL = CostModel()


def _check_frac(name: str, value: float | None, hi: float) -> None:
    if value is not None and not (0.0 < float(value) <= hi):
        raise ValueError(f"{name} must be in (0, {hi:g}]")


@dataclass(frozen=True)
class ConstraintsConfig:
    """
    Post-signal portfolio constraints; ``None`` disables a constraint.

    Group caps use ``sector_group_column`` labels. ``sector_cap_mode`` governs the group gross
    cap; ``constraints_mode`` governs the group net cap, turnover budget and ADV cap.
    """

    sector_gross_cap_fraction: float | None = None
    sector_cap_mode: BreachMode = BreachMode.RESCALE
    sector_group_column: str = "Sector"
    group_net_cap_fraction: float | None = None
    turnover_budget_fraction: float | None = None
    adv_participation_fraction: float | None = None
    constraints_mode: BreachMode = BreachMode.RESCALE

    def __post_init__(self) -> None:
        object.__setattr__(self, "sector_cap_mode", BreachMode(self.sector_cap_mode))
        object.__setattr__(self, "constraints_mode", BreachMode(self.constraints_mode))
        _check_frac("sector_gross_cap_fraction", self.sector_gross_cap_fraction, 1.0)
        _check_frac("group_net_cap_fraction", self.group_net_cap_fraction, 1.0)
        _check_frac("turnover_budget_fraction", self.turnover_budget_fraction, 2.0)
        _check_frac("adv_participation_fraction", self.adv_participation_fraction, 1.0)

    @property
    def group_caps_on(self) -> bool:
        """True when a group gross or group net cap is set (group labels are then required)."""
        return self.sector_gross_cap_fraction is not None or self.group_net_cap_fraction is not None

    @property
    def breach_modes(self) -> tuple[BreachMode, BreachMode, BreachMode, BreachMode]:
        """Modes in simulator breach-column order: group gross, group net, turnover, ADV."""
        m = self.constraints_mode
        return (self.sector_cap_mode, m, m, m)


DEFAULT_CONSTRAINTS = ConstraintsConfig()
