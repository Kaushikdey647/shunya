"""Train a network walk-forward and use it like any ``alpha(ctx)``. :class:`shunya.ml.spec.ModelSpec` builds these."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch

from shunya.algorithm.alpha_context import AlphaContext
from shunya.ml import losses
from shunya.ml.dataset import SCALINGS, Dataset, Features, Fold, build_dataset, neutralize, walk_forward
from shunya.ml.losses import Loss, get_loss
from shunya.ml.networks import NetworkFactory, describe, linear, run

_IMPORTANCE_DAYS = 120


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def t_statistic(daily: np.ndarray, overlap: int) -> float | None:
    """How many standard errors the mean is from zero, allowing for ``overlap`` days shared by neighbours (Newey-West)."""
    x = daily[np.isfinite(daily)]
    if len(x) <= max(overlap, 2):
        return None
    d = x - x.mean()
    variance = float(d @ d)
    for lag in range(1, overlap + 1):
        variance += 2.0 * (1.0 - lag / (overlap + 1)) * float(d[lag:] @ d[:-lag])
    return float(x.mean() * len(x) / np.sqrt(variance)) if variance > 0 else None


def _finite(x: float | None) -> float | None:
    return float(x) if x is not None and np.isfinite(x) else None


@dataclass
class Model:
    """A network that trains itself when called with a context, and returns its predictions.

    Every calendar year from ``first_test`` is predicted by networks that saw only earlier years, so the whole
    backtest is out of sample. Before ``first_test`` there are no predictions and no positions.

    - ``features``: name to ``f(ctx) -> panel``, using past data only. This is checked.
    - ``network``: ``f(n_features) -> torch.nn.Module``; see :mod:`shunya.ml.networks`.
    - ``loss``: a name from :data:`shunya.ml.losses.LOSSES` or a custom :class:`~shunya.ml.losses.Loss`.
    - ``horizon``: sessions ahead to predict. Portfolio losses always use daily returns.
    - ``long_only``, ``cost``: for portfolio losses, whether the weights may be negative and the cost per unit traded.
    - ``neutral``: learn and output only what beta and volatility do not explain. Without it, scores tend to become a
      bet on calm stocks. Not for portfolio losses.
    - ``scaling``: each day's features as ``rank`` (-1 to 1), ``zscore`` or ``none``.
    - ``lookback``: give the network the last ``lookback`` days of features instead of today's only.
    - ``seeds``: networks trained per year from different starting points; their predictions are averaged.
    """

    features: Features
    network: NetworkFactory = field(default_factory=linear)
    loss: str | Loss = "ic"
    horizon: int = 21
    neutral: bool = False
    long_only: bool = False
    cost: float = 0.001
    first_test: str = "2019-01-01"
    valid_days: int = 252
    scaling: str = "rank"
    lookback: int = 1
    epochs: int = 40
    patience: int = 6
    batch_days: int = 32
    block_days: int = 126
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    seeds: int = 3
    log: Callable[[str], None] = field(default=lambda _message: None, repr=False)
    report: dict[str, Any] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.loss = get_loss(self.loss)
        if self.scaling not in SCALINGS:
            raise ValueError(f"scaling must be one of {', '.join(SCALINGS)}")
        for name in ("horizon", "lookback", "epochs", "patience", "batch_days", "seeds"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.valid_days < 20 or self.block_days < 20:
            raise ValueError("valid_days and block_days must be at least 20")
        pd.Timestamp(self.first_test)
        if self.loss.portfolio:
            if self.neutral:
                raise ValueError("neutral works with score losses only; portfolio losses choose their own risk")
            self.horizon = 1

    @property
    def _loss(self) -> Loss:
        assert isinstance(self.loss, Loss)
        return self.loss

    def settings(self) -> dict[str, Any]:
        """JSON-ready hyperparameters, known before training."""
        keys = (
            "horizon", "neutral", "first_test", "valid_days", "scaling", "lookback", "epochs", "patience", "learning_rate",
            "weight_decay", "seeds",
        )  # fmt: skip
        out: dict[str, Any] = {
            "loss": self._loss.name,
            "loss_description": self._loss.description,
            "output": "portfolio weights" if self._loss.portfolio else "scores",
            **{k: getattr(self, k) for k in keys},
        }
        extra = ("long_only", "cost", "block_days") if self._loss.portfolio else ("batch_days",)
        return out | {k: getattr(self, k) for k in extra}

    # --- training -----------------------------------------------------------------------------

    def __call__(self, ctx: AlphaContext) -> np.ndarray:
        """Train on ``ctx`` and return out-of-sample scores or weights; fills :attr:`report`."""
        data = build_dataset(self.features, ctx, horizon=self.horizon, scaling=self.scaling, neutral=self.neutral)
        folds = walk_forward(data.dates, self.first_test, gap=self.horizon + 1, valid_days=self.valid_days)
        self.log(f"{len(data.names)} features, {len(folds)} yearly steps, networks trained per step: {self.seeds}.")
        out = np.full(data.known.shape, np.nan, dtype=np.float32)
        reports, nets = [], []
        for i, fold in enumerate(folds):
            trained = [self._fit(data, fold, seed=1000 * i + s) for s in range(self.seeds)]
            nets = [net for net, _ in trained]
            rows = np.arange(*fold.test)
            out[rows] = self._predict(nets, data, rows)
            if data.risk is not None:
                out[rows] = neutralize(out[rows], data.risk[rows])
            reports.append(self._fold_report(data, fold, out, [h for _, h in trained]))
            r = reports[-1]
            self.log(f"{r['label']}: IC {r['ic'] or 0:.3f}, accuracy {r['accuracy'] or 0:.1%}.")
        self.report = self._report(data, folds, reports, out, nets)
        return out

    def _batch(self, data: Dataset, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """Features and mask of ``rows``, keeping only stocks known on one of them."""
        cols = np.flatnonzero(data.known[rows].any(axis=0))
        if self.lookback > 1:
            steps = np.maximum(rows[:, None] + np.arange(1 - self.lookback, 1), 0)
            block = data.x[steps][:, :, cols].transpose(0, 2, 1, 3)
        else:
            block = data.x[np.ix_(rows, cols)]
        mask = data.known[np.ix_(rows, cols)]
        device = _device()
        return torch.from_numpy(block.astype(np.float32)).to(device), torch.from_numpy(mask).to(device), cols

    def _step(self, net: torch.nn.Module, data: Dataset, rows: np.ndarray) -> torch.Tensor:
        """Loss of one batch."""
        x, mask, cols = self._batch(data, rows)
        source = data.daily if self._loss.portfolio else data.target
        y = torch.from_numpy(source[np.ix_(rows, cols)]).to(x.device)
        pred = run(net, x, mask)
        if self._loss.portfolio:
            weights = losses.allocate(pred, mask, long_only=self.long_only)
            return self._loss.fn(losses.net_returns(weights, y.nan_to_num(0.0), self.cost))
        mask = mask & torch.isfinite(y)
        return self._loss.fn(pred, y.nan_to_num(0.0), mask)

    def _batches(self, span: tuple[int, int], rng: np.random.Generator) -> list[np.ndarray]:
        """Shuffled batches: single days for score losses, unbroken blocks of days for portfolio losses."""
        if self._loss.portfolio:
            size = min(self.block_days, span[1] - span[0])
            starts = np.arange(span[0] + rng.integers(0, max((span[1] - span[0]) % size, 1)), span[1] - size + 1, size)
            return [np.arange(s, s + size) for s in rng.permutation(starts)]
        # Neighbouring days share most of a long horizon, so a few of them per horizon carry the information.
        stride = max(1, self.horizon // 4)
        days = rng.permutation(np.arange(span[0] + rng.integers(0, stride), span[1], stride))
        return [np.sort(b) for b in np.array_split(days, max(1, round(len(days) / self.batch_days)))]

    def _evaluate(self, net: torch.nn.Module, data: Dataset, span: tuple[int, int]) -> float:
        net.eval()
        blocks = [np.arange(*span)] if self._loss.portfolio else np.array_split(np.arange(*span), max(1, (span[1] - span[0]) // 64))
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)  # the pairwise loss draws pairs; compare epochs on the same ones
            return float(np.mean([self._step(net, data, b).item() for b in blocks]))

    def _fit(self, data: Dataset, fold: Fold, *, seed: int) -> tuple[torch.nn.Module, dict[str, Any]]:
        """Train one network and keep the epoch with the lowest validation loss."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        usable = np.flatnonzero(data.known[: fold.train[1]].any(axis=1))
        if len(usable) == 0:
            raise ValueError("no stock has features in the training period")
        span = (int(usable[0]), fold.train[1])
        net = self.network(len(data.names)).to(_device())
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        history: dict[str, Any] = {"train": [], "valid": [], "best_epoch": 0}
        best, best_state = self._evaluate(net, data, fold.valid), deepcopy(net.state_dict())
        history["untrained"] = best
        for epoch in range(1, self.epochs + 1):
            net.train()
            seen = []
            for rows in self._batches(span, rng):
                loss = self._step(net, data, rows)
                if not torch.isfinite(loss):
                    raise ValueError(f"the {self._loss.name} loss became {loss.item()} in epoch {epoch}; try a lower learning_rate")
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                seen.append(loss.item())
            valid = self._evaluate(net, data, fold.valid)
            history["train"].append(float(np.mean(seen)))
            history["valid"].append(valid)
            if valid < best:
                best, best_state, history["best_epoch"] = valid, deepcopy(net.state_dict()), epoch
            elif epoch - history["best_epoch"] >= self.patience:
                break
        net.load_state_dict(best_state)
        history["test"] = self._evaluate(net, data, self._scored(data, fold.test))
        return net.eval(), history

    @staticmethod
    def _scored(data: Dataset, span: tuple[int, int]) -> tuple[int, int]:
        """The part of ``span`` whose returns are complete; the newest days are not yet."""
        stop = min(span[1], len(data.dates) - data.horizon - 1)
        return (span[0], stop) if stop > span[0] else (max(0, stop - 1), stop)

    def _predict(self, nets: list[torch.nn.Module], data: Dataset, rows: np.ndarray) -> np.ndarray:
        """Average output of ``nets`` for ``rows``; NaN for unknown stocks."""
        out = np.full((len(rows), data.known.shape[1]), np.nan, dtype=np.float32)
        with torch.no_grad():
            for part in np.array_split(np.arange(len(rows)), max(1, len(rows) // 64)):
                block, mask, cols = self._batch(data, rows[part])
                if len(cols) == 0:
                    continue
                total = torch.zeros(mask.shape, device=mask.device)
                for net in nets:
                    pred = run(net, block, mask)
                    total += (
                        losses.allocate(pred, mask, long_only=self.long_only)
                        if self._loss.portfolio
                        else losses.standardize(pred, mask)
                    )
                mean = (total / len(nets)).masked_fill(~mask, torch.nan)
                out[np.ix_(part, cols)] = mean.cpu().numpy()
        return out

    # --- reporting ----------------------------------------------------------------------------

    @staticmethod
    def _daily_scores(scores: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rank correlation, and share of stocks put on the right side of the median, per day."""
        both = np.isfinite(scores) & np.isfinite(target)
        s = pd.DataFrame(np.where(both, scores, np.nan)).rank(axis=1)
        r = pd.DataFrame(np.where(both, target, np.nan)).rank(axis=1)
        enough = both.sum(axis=1) >= 5
        corr = s.corrwith(r, axis=1).to_numpy(dtype=float)
        middle = (both.sum(axis=1) + 1)[:, None] / 2.0
        right = np.where(both, (s.to_numpy() > middle) == (r.to_numpy() > middle), False).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            hit = right / both.sum(axis=1)
        return np.where(enough, corr, np.nan), np.where(enough, hit, np.nan)

    def _quality(self, data: Dataset, out: np.ndarray, rows: slice) -> dict[str, float | None]:
        corr, hit = self._daily_scores(out[rows], data.target[rows])
        some = np.isfinite(corr).any()
        return {
            "ic": _finite(np.nanmean(corr)) if some else None,
            "ic_t": t_statistic(corr, data.horizon),
            "accuracy": _finite(np.nanmean(hit)) if np.isfinite(hit).any() else None,
        }

    def _fold_report(self, data: Dataset, fold: Fold, out: np.ndarray, histories: list[dict[str, Any]]) -> dict[str, Any]:
        def span(part: tuple[int, int]) -> dict[str, Any]:
            return {
                "start": str(data.dates[part[0]].date()),
                "end": str(data.dates[part[1] - 1].date()),
                "samples": int(data.known[slice(*part)].sum()),
            }

        return {
            "label": str(data.dates[fold.test[0]].year),
            "train": span(fold.train),
            "valid": span(fold.valid),
            "test": span(fold.test),
            "networks": histories,
            "valid_loss": float(np.mean([min([h["untrained"], *h["valid"]]) for h in histories])),
            "test_loss": float(np.mean([h["test"] for h in histories])),
            **self._quality(data, out, slice(*fold.test)),
        }

    def _importance(self, nets: list[torch.nn.Module], data: Dataset, fold: Fold) -> list[dict[str, Any]]:
        """Loss of rank correlation in the last test year when one feature is shuffled between stocks."""
        rows = np.unique(np.linspace(*self._scored(data, fold.test), _IMPORTANCE_DAYS, endpoint=False).astype(int))
        rng = np.random.default_rng(0)

        def score() -> float:
            corr, _ = self._daily_scores(self._predict(nets, data, rows), data.target[rows])
            return float(np.nanmean(corr)) if np.isfinite(corr).any() else 0.0

        base = score()
        out = []
        days = slice(max(0, int(rows[0]) - self.lookback + 1), int(rows[-1]) + 1)
        for j, name in enumerate(data.names):
            original = data.x[days, :, j].copy()
            for t in range(days.start, days.stop):
                cols = np.flatnonzero(data.known[t])
                data.x[t, cols, j] = data.x[t, rng.permutation(cols), j]
            out.append({"name": name, "coverage": data.coverage[name], "ic_drop": base - score()})
            data.x[days, :, j] = original
        return out

    def _report(
        self, data: Dataset, folds: list[Fold], reports: list[dict[str, Any]], out: np.ndarray, nets: list[torch.nn.Module]
    ) -> dict[str, Any]:
        begin = folds[0].test[0]
        market = np.where(data.known, data.daily, np.nan)[begin:]
        daily = np.array([np.nanmean(r) for r in market if np.isfinite(r).any()])
        per_day = data.known[begin:].sum(axis=1)
        return {
            "settings": self.settings(),
            "architecture": describe(nets[0]),
            "dataset": {
                "start": str(data.dates[0].date()),
                "end": str(data.dates[-1].date()),
                "stocks": int(data.known.any(axis=0).sum()),
                "stocks_per_day": float(per_day.mean()),
                "samples": int(data.known.sum()),
                "features": self._importance(nets, data, folds[-1]),
            },
            "folds": reports,
            "test_loss": float(np.mean([r["test_loss"] for r in reports])),
            "valid_loss": float(np.mean([r["valid_loss"] for r in reports])),
            "equal_weight": {
                "annual_return_pct": float((np.prod(1 + daily) ** (losses.TRADING_DAYS / len(daily)) - 1) * 100),
                "sharpe_ratio": float(daily.mean() / daily.std() * losses.TRADING_DAYS**0.5),
            },
            **self._quality(data, out, slice(begin, None)),
        }
