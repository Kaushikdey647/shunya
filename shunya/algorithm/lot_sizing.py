"""Whole-share positions that follow an ideal portfolio as closely as the capital and share prices allow.

Rounding each name on its own leaves out every stock that costs more than its target. Here the holdings are chosen
together: :func:`fit_whole_shares` minimizes the expected tracking error against the ideal (fractional) portfolio plus
the cost of trading there, so a name that is too expensive is replaced by affordable ones that move like it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

TRADING_DAYS = 252
# Yearly tracking error (as a fraction of capital) that saving a turnover of 100% is worth.
TRADE_PENALTY = 0.01
# Targets come from float32 weights, which can land a hair under a whole share.
_BUDGET_SLACK = 1e-3
_EPS = 1e-12

Array = npt.NDArray[np.float64]


def shrunk_covariance(returns: Array) -> Array:
    """Daily covariance of ``(days, names)`` returns, shrunk towards one common correlation (Ledoit & Wolf, 2004).

    With more names than days the sample covariance sees hedges that do not exist. Missing returns take the day's
    average, and names with fewer than 20 returns the median volatility.
    """
    seen = np.isfinite(returns)
    market = np.array([row[ok].mean() if ok.any() else 0.0 for row, ok in zip(returns, seen, strict=True)])
    x = np.where(seen, returns, market[:, None])
    t, n = x.shape
    x = x - x.mean(axis=0)
    sample = x.T @ x / t
    sd = np.sqrt(np.diag(sample))
    known = (seen.sum(axis=0) >= 20) & (sd > 0)
    if n < 2 or not known.any():
        return np.asarray(np.diag(np.where(sd > 0, sd, 0.01) ** 2))
    corr = sample / np.maximum(np.outer(sd, sd), _EPS)
    rho = float((corr.sum() - np.trace(corr)) / (n * (n - 1)))
    prior = rho * np.outer(sd, sd)
    np.fill_diagonal(prior, sd**2)

    y = x**2
    pi_mat = y.T @ y / t - sample**2
    theta = (x**3).T @ x / t - (sd**2)[:, None] * sample
    np.fill_diagonal(theta, 0.0)
    rho_hat = np.trace(pi_mat) + rho * float((np.outer(1 / np.maximum(sd, _EPS), sd) * theta).sum())
    gamma = float(((sample - prior) ** 2).sum())
    k = (pi_mat.sum() - rho_hat) / gamma / t if gamma > 0 else 1.0
    cov = (w := min(1.0, max(0.0, float(k)))) * prior + (1 - w) * sample

    typical = float(np.median(sd[known]))
    for j in np.flatnonzero(~known):
        cov[j, :] = cov[:, j] = max(rho, 0.0) * typical * sd
        cov[j, j] = typical**2
    return np.asarray(cov)


@dataclass(frozen=True)
class LotFit:
    """Chosen whole shares and how well they follow the ideal portfolio."""

    shares: npt.NDArray[np.int64]
    tracking_error: float
    """Expected yearly tracking error as a fraction of the capital."""


class _Search:
    """Local search over whole shares: best single change first, then exchanges between two names."""

    def __init__(  # noqa: PLR0913
        self, target: Array, prices: Array, cov: Array, held: Array, floor: Array, most: Array, penalty: float
    ) -> None:
        self.p, self.held, self.penalty = prices, held, penalty
        self.t = target * prices
        self.capital = float(np.abs(self.t).sum())
        self.budget = self.capital * (1 + _BUDGET_SLACK)
        self.cov = cov * TRADING_DAYS / self.capital**2
        self.sign = np.sign(target)
        self.floor = np.maximum(np.ceil(floor * self.sign - 1e-9), 0.0)  # shares that must stay, as a magnitude
        self.most = np.maximum(np.where(self.sign != 0, most, 0.0), self.floor)

    def start(self, n: Array) -> None:
        """Begin the search at shares ``n``, moved inside the limits."""
        self.n = self._size(n) * self.sign
        self._refresh()

    def _size(self, n: Array) -> Array:
        return np.asarray(np.clip(np.round(n * self.sign), self.floor, self.most))

    def _refresh(self) -> None:
        d = self.n * self.p - self.t
        self.g = self.cov @ d
        self.var = max(float(d @ self.g), 0.0)
        self.gross = float(np.abs(self.n * self.p).sum())

    def _cost(self, n: Array) -> Array:
        return np.asarray(self.penalty * np.abs(n - self.held) * self.p / self.capital)

    def value(self) -> float:
        """Tracking error plus the charge for the trades."""
        return self.var**0.5 + float(self._cost(self.n).sum())

    def trim(self) -> None:
        """Sell the least useful shares until the book costs no more than the ideal one."""
        while self.gross > self.budget:
            can = np.abs(self.n) > self.floor
            if not can.any():
                return
            step = -self.sign * self.p
            worse = np.where(can, (2 * step * self.g + step**2 * np.diag(self.cov)) / self.p, np.inf)
            i = int(np.argmin(worse))
            self.n[i] -= self.sign[i]
            self._refresh()

    def improve_one(self) -> bool:
        """Apply the best change of a single name; ``False`` when none helps."""
        diag = np.maximum(np.diag(self.cov), _EPS / self.capital**2)
        best = self.n - self.g / (diag * self.p)  # where a name alone would minimize the tracking error
        now = self._cost(self.n)
        gain, move = 1e-9, None
        for cand in (np.floor(best), np.ceil(best), self.held, self.n + 1, self.n - 1):
            size = self._size(cand)
            new = size * self.sign
            d = (new - self.n) * self.p
            var = np.maximum(self.var + 2 * d * self.g + d**2 * np.diag(self.cov), 0.0)
            fits = self.gross + (size - np.abs(self.n)) * self.p <= self.budget
            better = np.where(fits | (size < np.abs(self.n)), self.var**0.5 - np.sqrt(var) + now - self._cost(new), -1.0)
            i = int(np.argmax(better))
            if better[i] > gain:
                gain, move = float(better[i]), (i, float(new[i]))
        if move is None:
            return False
        self.n[move[0]] = move[1]
        self._refresh()
        return True

    def improve_pair(self) -> bool:
        """Give up one share of a name for one share of another; needed when the capital is used up."""
        can_sell = np.abs(self.n) > self.floor
        can_buy = np.abs(self.n) < self.most
        if not can_sell.any():
            return False
        out, into = -self.sign * self.p, self.sign * self.p
        diag = np.diag(self.cov)
        var = (
            self.var
            + (2 * out * self.g + out**2 * diag)[:, None]
            + (2 * into * self.g + into**2 * diag)[None, :]
            + 2 * np.outer(out, into) * self.cov
        )
        now = self._cost(self.n)
        better = (
            self.var**0.5
            - np.sqrt(np.maximum(var, 0.0))
            + (now - self._cost(self.n - self.sign))[:, None]
            + (now - self._cost(self.n + self.sign))[None, :]
        )
        fits = self.gross - self.p[:, None] + self.p[None, :] <= self.budget
        better = np.where(fits & can_sell[:, None] & can_buy[None, :], better, -1.0)
        np.fill_diagonal(better, -1.0)
        i, j = np.unravel_index(int(np.argmax(better)), better.shape)
        if better[i, j] <= 1e-9:
            return False
        self.n[i] -= self.sign[i]
        self.n[j] += self.sign[j]
        self._refresh()
        return True

    def run(self, n: Array) -> tuple[float, Array, float]:
        """``(value, shares, tracking error)`` of the best point reached from ``n``."""
        self.start(n)
        self.trim()
        for _ in range(50 * len(self.p)):
            if not self.improve_one() and not self.improve_pair():
                break
        return self.value(), self.n.copy(), self.var**0.5


def fit_whole_shares(  # noqa: PLR0913
    target: Array,
    prices: Array,
    cov: Array,
    *,
    held: Array | None = None,
    floor: Array | None = None,
    max_value: float = np.inf,
    trade_penalty: float = TRADE_PENALTY,
) -> LotFit:
    """Whole shares closest to the signed fractional ``target`` shares.

    - Never holds a name the target does not, nor on the other side, and never costs more than the target does.
    - ``held`` are today's shares: a trade has to improve the fit by more than ``trade_penalty`` charges for it.
    - ``floor`` are shares that must stay (signed like the target), e.g. those of sleeves that do not trade now.
    - ``max_value`` is the most money in one name, unless its target already asks for more.
    """
    zero = np.zeros(len(target))
    held, floor = zero if held is None else held, zero if floor is None else floor
    if not np.any(target):
        return LotFit(np.zeros(len(target), dtype=np.int64), 0.0)
    most = np.floor(np.maximum(max_value, np.abs(target * prices) * (1 + _BUDGET_SLACK)) / prices)
    search = _Search(target, prices, cov, held, floor, most, trade_penalty)
    _, shares, error = min((search.run(s) for s in (np.trunc(target), held)), key=lambda r: r[0])
    return LotFit(shares.astype(np.int64), error)


class WholeShareSizer:
    """Whole-share dollar targets for the bars of a backtest, chosen as the live runner does.

    Takes ``(T, n)`` adjusted closes and the raw / adjusted price ratio, because whole shares are counted at raw
    prices. The chosen shares are kept per bar: :meth:`replay` returns them again, e.g. for a run with other costs.
    """

    def __init__(self, close: Array, raw_ratio: Array) -> None:
        self._close = np.asarray(close, dtype=float)
        self._ratio = np.where(np.isfinite(raw_ratio) & (raw_ratio > 0), raw_ratio, 1.0).astype(float)
        self._returns = np.full_like(self._close, np.nan)
        self._returns[1:] = self._close[1:] / self._close[:-1] - 1.0
        self._chosen: dict[int, Array] = {}

    def fit(self, bar: int, dollars: Array, shares: Array) -> Array:
        """Dollar targets on ``bar`` for the ideal ``dollars``, given the adjusted ``shares`` held."""
        t, price, ratio = int(bar), self._close[int(bar)], self._ratio[int(bar)]
        held = np.asarray(shares, dtype=float)
        out = np.zeros(len(price))
        j = np.flatnonzero((np.asarray(dollars) != 0) & np.isfinite(price) & (price > 0))
        if len(j):
            raw = price[j] * ratio[j]
            now = np.round(held[j] / ratio[j])
            cov = shrunk_covariance(self._returns[max(0, t - TRADING_DAYS + 1) : t + 1, j])
            want = fit_whole_shares(np.asarray(dollars, dtype=float)[j] / raw, raw, cov, held=now).shares
            # Reinvested dividends leave fractions in adjusted shares; a name that stays keeps them.
            out[j] = np.where(want == now, held[j], want * ratio[j])
        self._chosen[t] = out
        return self._dollars(out, price)

    def replay(self, bar: int, dollars: Array, shares: Array) -> Array:  # noqa: ARG002 - same signature as ``fit``
        """Dollar targets of the shares :meth:`fit` chose on ``bar``."""
        return self._dollars(self._chosen[int(bar)], self._close[int(bar)])

    @staticmethod
    def _dollars(shares: Array, price: Array) -> Array:
        return np.asarray(np.where(shares != 0, shares * np.nan_to_num(price), 0.0), dtype=np.float32)


__all__ = ["TRADE_PENALTY", "LotFit", "WholeShareSizer", "fit_whole_shares", "shrunk_covariance"]
