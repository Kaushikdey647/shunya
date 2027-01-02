"""Training losses for panels of daily stock returns.

Two families, and the choice decides what a model's output means:

- **Score losses** compare predictions with each stock's later return. The output ranks stocks, and ``CONFIG`` turns
  the ranking into positions as for any algorithm.
- **Portfolio losses** turn the output into weights, hold them, and score the daily profit after costs. The output
  *is* the portfolio.

Every tensor is ``(days, stocks)`` and ``mask`` marks the stocks that count on a day.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.nn import functional as F

_EPS = 1e-8
TRADING_DAYS = 252.0

Tensor = torch.Tensor


def _day_mean(x: Tensor, mask: Tensor) -> Tensor:
    """Mean over the day's stocks, ``(days, 1)``."""
    return (x * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp(min=1)


def standardize(x: Tensor, mask: Tensor) -> Tensor:
    """Each day's values with mean 0 and standard deviation 1; 0 outside ``mask``."""
    x = torch.where(mask, x, 0.0)
    d = (x - _day_mean(x, mask)) * mask
    return d / (_day_mean(d * d, mask) + _EPS).sqrt()


def correlation(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Correlation between prediction and target per day."""
    return _day_mean(standardize(pred, mask) * standardize(target, mask), mask).squeeze(-1)


def mse(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Mean squared error against the standardized return."""
    return ((pred - standardize(target, mask)) ** 2)[mask].mean()


def huber(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Squared error for small misses and absolute error for large ones, so single extreme returns count less."""
    return F.huber_loss(pred[mask], standardize(target, mask)[mask])


def ic(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """One minus the daily correlation (information coefficient): only the relative order and size matter."""
    return 1.0 - correlation(pred, target, mask).mean()


def pairwise(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Logistic loss on random pairs of stocks of the same day: the better one should score higher."""
    other = torch.randperm(pred.shape[1], device=pred.device)
    both = mask & mask[:, other] & (target != target[:, other])
    sign = torch.sign(target - target[:, other])
    return F.softplus(-sign * (pred - pred[:, other]))[both].mean()


def direction(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Cross-entropy on whether a stock beats the day's average; the output is a log-odds."""
    return F.binary_cross_entropy_with_logits(pred[mask], (target > _day_mean(target, mask))[mask].float())


def allocate(score: Tensor, mask: Tensor, *, long_only: bool) -> Tensor:
    """Differentiable weights with gross 1: a softmax when buying only, otherwise demeaned scores."""
    if long_only:
        return torch.softmax(score.masked_fill(~mask, -torch.inf), dim=-1).nan_to_num(0.0)
    d = (score - _day_mean(score, mask)) * mask
    return d / d.abs().sum(-1, keepdim=True).clamp(min=_EPS)


def net_returns(weights: Tensor, returns: Tensor, cost: float) -> Tensor:
    """Daily portfolio return after ``cost`` per unit traded; the first day pays for building the book."""
    before = torch.cat([torch.zeros_like(weights[:1]), weights[:-1]])
    return (weights * returns).sum(-1) - cost * (weights - before).abs().sum(-1)


def sharpe(daily: Tensor) -> Tensor:
    """Negative yearly Sharpe ratio."""
    return -daily.mean() / (daily.std() + 1e-4) * TRADING_DAYS**0.5


def utility(daily: Tensor, risk_aversion: float = 5.0) -> Tensor:
    """Negative yearly return minus a penalty on variance; unlike Sharpe it also prices the size of the bet."""
    return -(daily.mean() - 0.5 * risk_aversion * daily.var()) * TRADING_DAYS


def downside(daily: Tensor) -> Tensor:
    """Negative yearly Sortino ratio: only losing days count as risk."""
    return -daily.mean() / (daily.clamp(max=0).square().mean().sqrt() + 1e-4) * TRADING_DAYS**0.5


@dataclass(frozen=True)
class Loss:
    """A named loss; ``portfolio`` losses take the net daily return series instead of a target."""

    name: str
    fn: Callable[..., Tensor]
    portfolio: bool = False

    @property
    def description(self) -> str:
        """First paragraph of the function's docstring."""
        return " ".join((self.fn.__doc__ or self.name).split("\n\n")[0].split())


LOSSES: dict[str, Loss] = {
    **{fn.__name__: Loss(fn.__name__, fn) for fn in (mse, huber, ic, pairwise, direction)},
    **{fn.__name__: Loss(fn.__name__, fn, portfolio=True) for fn in (sharpe, utility, downside)},
}


def get_loss(loss: str | Loss) -> Loss:
    """Look up a built-in loss by name, or pass a custom :class:`Loss` through."""
    if isinstance(loss, Loss):
        return loss
    if loss not in LOSSES:
        raise ValueError(f"unknown loss {loss!r}; use one of {', '.join(LOSSES)} or a Loss")
    return LOSSES[loss]
