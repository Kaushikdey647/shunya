"""Daily auction runner: a scheduler calls :func:`tick`, which decides what is due.

Every sleeve declares an execution mode; each mode has its own run per book and session. Times come from
Alpaca's calendar, so holidays, half-days and DST need no special casing.

``open`` (signal session ``T``, next session ``N``):

* submit window: ``T.close + submit_after_close`` .. ``N.open - submit_before_open``
  (20:15 → 09:22 ET on a normal day; Alpaca accepts OPG orders from 19:00 ET until 09:28 ET).
* reconcile: from ``N.open + reconcile_after_open`` onwards. What the auction left unfilled is sent once more as
  market orders, and the run is settled when those are done.

``close`` (signal and fill on the same session ``T``):

* submit window: once the bars up to ``T.close - 30 min`` are served .. ``T.close - submit_before_close``
  (15:45:10 → 15:49 ET; Alpaca rejects CLS orders after 15:50 ET). The window is short, so the scheduler must
  call :func:`tick` at least once a minute there (``shunya-live run`` does).
* reconcile: from ``T.close + reconcile_after_close`` onwards.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import urllib.request
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, UTC
from typing import Any
from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np

from shunya.algorithm.lot_sizing import fit_whole_shares, shrunk_covariance
from shunya.algorithm.sleeve_netting import allocate_proportional_by_request, sum_target_maps
from shunya.algorithm.reconciliation import required_delta_shares
from shunya.algorithm.risk_engine import PortfolioRiskEngine, RiskVetConfig
from shunya.algorithm.targets import apply_constraints_config, constraints_from_mapping
from shunya.data.fints import FinTs
from shunya.enums import ExecutionMode, KillLevel, OrderSide, RunStatus, SleeveStatus, TickStatus
from shunya.live import signals
from shunya.live.broker import Broker, KillSwitchEngaged, OrderView, PositionView, Session
from shunya.live.control import engage_kill, read_control
from shunya.live.store import Book, OrderRow, PostgresLiveStore, Run, Sleeve
from shunya.time.cutoffs import PRECLOSE_DELAY, PRECLOSE_LEAD

_log = logging.getLogger(__name__)

TERMINAL_ORDER_STATES = {"filled", "canceled", "expired", "rejected", "done_for_day", "replaced", "stopped"}


# Client order id ending ("-2", "-3", ...) of the market orders that finish what an earlier order left unfilled.
_COMPLETION = re.compile(r"-\d$")
# Ending of the orders that open the other side of a reversed position. Alpaca takes no order through zero and none
# while the closing order works, so they wait for it in status ``WAITING``.
REVERSAL_SUFFIX = "-r"
WAITING = "waiting"


class AutoHalt(RuntimeError):
    """Safety trigger: the runner engages the kill switch (level ``cancel``) with this reason."""


@dataclass(frozen=True)
class RunnerConfig:
    """Timing and safety thresholds (book ``risk_config`` can override the safety ones)."""

    # 20:15 ET on a normal day: late prints / corrections have settled into the daily bar.
    submit_after_close: timedelta = timedelta(hours=4, minutes=15)
    submit_before_open: timedelta = timedelta(minutes=8)
    reconcile_after_open: timedelta = timedelta(minutes=5)
    # The free SIP plan serves the last pre-close bar 15 minutes late; a few seconds of slack on top.
    submit_after_cutoff: timedelta = PRECLOSE_DELAY + timedelta(seconds=5)
    submit_before_close: timedelta = timedelta(minutes=11)
    reconcile_after_close: timedelta = timedelta(minutes=15)
    # Completion orders still working by then are cancelled, so the run is settled before the close-mode window.
    stop_completing_before_close: timedelta = timedelta(minutes=45)
    # Times the unfilled rest of an order is sent again after the auction, one scheduler tick apart.
    completion_rounds: int = 3
    max_rejections: int = 3
    position_tolerance_shares: float = 0.5
    max_equity_jump: float = 0.25
    max_single_name_fraction: float = 0.10


FinTsLoader = Callable[[Sequence[str], date, int, ExecutionMode], FinTs]


@dataclass(frozen=True)
class SessionPlan:
    """Session whose bar feeds the signal and session whose auction fills it (the same one in ``close`` mode)."""

    signal: Session
    fill: Session
    mode: ExecutionMode = ExecutionMode.OPEN

    def submit_window(self, cfg: RunnerConfig) -> tuple[datetime, datetime]:
        """``[start, end)`` for order submission."""
        if self.mode is ExecutionMode.CLOSE:
            return self.fill.close - PRECLOSE_LEAD + cfg.submit_after_cutoff, self.fill.close - cfg.submit_before_close
        return self.signal.close + cfg.submit_after_close, self.fill.open - cfg.submit_before_open


def reconcile_time(session: Session, mode: ExecutionMode, cfg: RunnerConfig) -> datetime:
    """When the auction's fills are final."""
    if mode is ExecutionMode.CLOSE:
        return session.close + cfg.reconcile_after_close
    return session.open + cfg.reconcile_after_open


def plan_sessions(broker: Broker, now: datetime, mode: ExecutionMode = ExecutionMode.OPEN) -> SessionPlan:
    """The next auction of ``mode``.

    ``open``: ``T`` = last session closed by ``now``, filled at the session after it.
    ``close``: the first session that has not closed yet, for both.
    """
    sessions = broker.sessions(now.date() - timedelta(days=10), now.date() + timedelta(days=10))
    if mode is ExecutionMode.CLOSE:
        upcoming = [s for s in sessions if s.close > now]
        if not upcoming:
            raise RuntimeError("no upcoming session in the calendar window")
        return SessionPlan(signal=upcoming[0], fill=upcoming[0], mode=mode)
    closed = [s for s in sessions if s.close <= now]
    if not closed:
        raise RuntimeError("no completed session in the calendar window")
    t = closed[-1]
    later = [s for s in sessions if s.day > t.day]
    if not later:
        raise RuntimeError("no upcoming session in the calendar window")
    return SessionPlan(signal=t, fill=later[0])


def client_order_id(book_id: str, session_day: date, symbol: str, mode: ExecutionMode = ExecutionMode.OPEN) -> str:
    """Deterministic id so a retried run cannot double-submit (Alpaca rejects duplicates)."""
    suffix = "c" if mode is ExecutionMode.CLOSE else ""
    return f"shy-{book_id.replace('-', '')[:8]}-{session_day:%Y%m%d}{suffix}-{symbol}"[:48]


@dataclass
class OrderIntent:
    """Whole-share order for one symbol; ``signal_price`` is the price it was sized on.

    ``after_close`` marks the second half of a reversal, sent once the first has closed the old position.
    """

    symbol: str
    side: OrderSide
    qty: int
    client_order_id: str
    signal_price: float
    after_close: bool = False


@dataclass
class BookPlan:
    """Everything decided for a book before any order goes out."""

    equity: float
    book_capital: float
    sleeve_rows: list[dict[str, Any]]
    target_shares: dict[str, int]
    orders: list[OrderIntent]
    position_fit: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """JSON-safe overview for run ``detail`` and the CLI dry-run."""
        return {
            "equity": self.equity,
            "book_capital": self.book_capital,
            "n_orders": len(self.orders),
            "orders": [o.__dict__ for o in self.orders],
            "target_shares": self.target_shares,
            "position_fit": self.position_fit,
            "flags": self.flags,
            "messages": self.messages,
        }


def _risk_cfg(book: Book, cfg: RunnerConfig) -> dict[str, Any]:
    rc = dict(book.risk_config or {})
    return {
        "max_drawdown": rc.get("max_drawdown"),
        "max_equity_jump": float(rc.get("max_equity_jump", cfg.max_equity_jump)),
        "max_rejections": int(rc.get("max_rejections", cfg.max_rejections)),
        "max_single_name_fraction": float(rc.get("max_single_name_fraction", cfg.max_single_name_fraction)),
    }


def check_equity_guards(book: Book, equity: float, cfg: RunnerConfig) -> float:
    """Raise :class:`AutoHalt` on drawdown / implausible equity jump; return the new high-water mark."""
    rc = _risk_cfg(book, cfg)
    if book.last_equity and book.last_equity > 0:
        jump = abs(equity / book.last_equity - 1.0)
        if jump > rc["max_equity_jump"]:
            raise AutoHalt(f"equity moved {jump:.1%} since last run (limit {rc['max_equity_jump']:.0%})")
    hwm = max(float(book.hwm_equity or 0.0), equity)
    max_dd = rc["max_drawdown"]
    if max_dd and hwm > 0 and (hwm - equity) / hwm > float(max_dd):
        raise AutoHalt(f"drawdown {(hwm - equity) / hwm:.1%} exceeds {float(max_dd):.0%}")
    return hwm


def _apply_sleeve_constraints(  # noqa: PLR0913
    usd: dict[str, float],
    sleeve: Sleeve,
    fts: FinTs,
    signal_day: date,
    closes: Mapping[str, float],
    prev_shares: Mapping[str, float],
) -> tuple[dict[str, float], list[str]]:
    """Apply stored FinBT :class:`~shunya.algorithm.backtest_config.ConstraintsConfig` to sleeve dollar targets."""
    cons = constraints_from_mapping(sleeve.version.constraints)
    active = (
        cons.group_gross_cap_fraction is not None
        or cons.group_net_cap_fraction is not None
        or cons.turnover_budget_fraction is not None
        or cons.adv_participation_fraction is not None
    )
    if not active:
        return usd, []
    groups: dict[str, str] = {}
    if cons.group_caps_on:
        groups = signals.groups_on(fts, signal_day, cons.group_column)
    adv = signals.adv_usd_on(fts, signal_day) if cons.adv_participation_fraction is not None else {}
    current = {k: float(q) * float(closes.get(k, 0.0)) for k, q in prev_shares.items()}
    try:
        adjusted, msgs = apply_constraints_config(
            usd, constraints=cons, groups=groups, current_usd=current, adv_usd=adv
        )
    except ValueError as exc:
        raise AutoHalt(f"sleeve {sleeve.id} constraint breach: {exc}") from exc
    return adjusted, [f"sleeve {sleeve.id}: {m}" for m in msgs]


def fit_positions(  # noqa: PLR0913
    wanted: Mapping[str, float],
    fixed: Mapping[str, float],
    closes: Mapping[str, float],
    fts: FinTs | None,
    *,
    signal_day: date,
    held: Mapping[str, float],
    max_usd: float,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Whole shares per symbol for the book, and how well they follow the ``wanted`` fractional shares.

    ``fixed`` is the part of ``wanted`` that belongs to sleeves not trading now; it stays as it is.
    """
    out = {k: round(q) for k, q in wanted.items()}
    free = [k for k, q in wanted.items() if abs(q - fixed.get(k, 0.0)) > 1e-9 and abs(q) > 1e-9]
    if not free or fts is None:
        return out, {}
    col = lambda m: np.array([float(m.get(k, 0.0)) for k in free])  # noqa: E731
    target, prices = col(wanted), col(closes)
    cov = shrunk_covariance(signals.returns_until(fts, signal_day, free))
    fit = fit_whole_shares(target, prices, cov, held=col(held), floor=col(fixed), max_value=max_usd)
    out |= {k: int(n) for k, n in zip(free, fit.shares, strict=True)}
    dearest = int(np.argmax(prices))
    return out, {
        "names_wanted": len(free),
        "names_held": int(np.count_nonzero(fit.shares)),
        "names_below_one_share": int((np.abs(target) < 1).sum()),
        "usd_wanted": float(np.abs(target * prices).sum()),
        "usd_held": float(np.abs(fit.shares * prices).sum()),
        "tracking_error": fit.tracking_error,
        "highest_price": {"symbol": free[dearest], "price": float(prices[dearest])},
    }


def _settle_rounding(rows: Sequence[dict[str, Any]], active: Iterable[str], target: Mapping[str, int]) -> None:
    """Make the sleeves' shares add up to the whole-share ``target``; active sleeves split the difference."""
    ids = set(active)
    by_symbol: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_symbol.setdefault(r["symbol"], []).append(r)
    for sym, group in by_symbol.items():
        mine = [r for r in group if r["sleeve_id"] in ids]
        size = sum(abs(r["target_shares"]) for r in mine)
        gap = target[sym] - sum(r["target_shares"] for r in group)
        for r in mine:
            r["target_shares"] += gap * (abs(r["target_shares"]) / size if size else 1 / len(mine))


def _replace_untradable(
    sleeve_usd: dict[str, dict[str, float]],
    held: Mapping[str, Mapping[str, float]],
    closes: Mapping[str, float],
    broker: Broker,
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Move money meant for names Alpaca does not trade today to the sleeve's other names on the same side.

    ``held`` has the shares of the sleeves that trade now. A holding that cannot trade keeps its shares.
    """
    wanted = {k for sid in held for k, v in sleeve_usd[sid].items() if v} | {k for m in held.values() for k, q in m.items() if q}
    blocked = wanted - broker.tradable(wanted) if wanted else set()
    if not blocked:
        return sleeve_usd, []
    out = dict(sleeve_usd)
    for sid, shares in held.items():
        usd = sleeve_usd[sid]
        new = {k: shares.get(k, 0.0) * closes.get(k, 0.0) for k in blocked & ({*usd} | {*shares})}
        for sign in (1.0, -1.0):
            side = {k: v for k, v in usd.items() if v * sign > 0}
            rest = {k: v for k, v in side.items() if k not in blocked}
            budget = sum(side.values()) - sum(v for v in new.values() if v * sign > 0)
            k_scale = max(0.0, budget / sum(rest.values())) if rest else 0.0
            new |= {k: v * k_scale for k, v in rest.items()}
        out[sid] = {**dict.fromkeys(usd, 0.0), **new}
    return out, [f"not tradable at Alpaca: {', '.join(sorted(blocked))}"]


def _drop_unborrowable(
    sleeve_usd: dict[str, dict[str, float]], active: Iterable[str], broker: Broker
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Zero the short targets of the ``active`` sleeves where the book would be short a name nobody lends for free."""
    net_short = {k for k, v in sum_target_maps(list(sleeve_usd.values())).items() if v < 0}
    blocked = net_short - broker.shortable(net_short) if net_short else set()
    if not blocked:
        return sleeve_usd, []
    ids = set(active)
    out = {
        sid: {k: 0.0 if sid in ids and k in blocked and v < 0 else v for k, v in usd.items()}
        for sid, usd in sleeve_usd.items()
    }
    return out, [f"not shortable: {', '.join(sorted(blocked))}"]


def symbol_orders(  # noqa: PLR0913
    symbol: str, delta: int, target: int, *, settled: float, working: tuple[float, float], coid: str, price: float
) -> list[OrderIntent]:
    """Orders that move one symbol by ``delta`` shares towards ``target``.

    An order never goes through zero: a reversal is one order that closes the position and a second one, sent after
    it, that opens the other side. ``working`` are the open buy and sell quantities.
    """
    side = OrderSide.BUY if delta > 0 else OrderSide.SELL
    held = settled - working[1] if delta < 0 else -(settled + working[0])  # what this side can close
    close = min(abs(delta), max(0, math.floor(held)))
    opens = abs(delta) - close if target * delta > 0 else 0
    out = [OrderIntent(symbol, side, close, coid, price)] if close else []
    if opens and not 0 < held - close < 1:  # a leftover fraction of a share blocks the other side
        out.append(
            OrderIntent(symbol, side, opens, coid + REVERSAL_SUFFIX if close else coid, price, after_close=bool(close))
        )
    return out


def plan_book(  # noqa: C901, PLR0913
    book: Book,
    sleeves: Sequence[Sleeve],
    ledger: Mapping[str, Mapping[str, float]],
    broker: Broker,
    plan: SessionPlan,
    *,
    cfg: RunnerConfig,
    load_fin_ts: FinTsLoader,
) -> BookPlan:
    """Compute sleeve targets → constraints → net → risk vet → best whole shares → deltas vs Alpaca positions.

    Only active sleeves of ``plan.mode`` get new targets; the others keep the shares in their ledger.
    """
    acct = broker.account()
    if acct.trading_blocked:
        raise AutoHalt(f"Alpaca account trading_blocked (status={acct.status})")
    equity = acct.equity
    book_capital = equity * book.capital_fraction
    signal_day = plan.signal.day

    live = [s for s in sleeves if s.status is not SleeveStatus.RETIRED]
    trading = {s.id for s in live if s.version.execution_mode is plan.mode}
    active = [s for s in live if s.id in trading and s.status is SleeveStatus.ACTIVE]
    held = {sym for s in live for sym, q in ledger.get(s.id, {}).items() if abs(q) > 1e-9}
    need_data = sorted({t for s in active for t in s.version.tickers} | held)
    positions = {p.symbol: p for p in broker.positions()}

    closes: dict[str, float] = {}
    fts: FinTs | None = None
    if need_data:
        lookback = max([s.version.lookback_days for s in active] or [30])
        fts = load_fin_ts(need_data, signal_day, lookback, plan.mode)
        closes = signals.closes_on(fts, signal_day)
    for sym in held:  # fall back to broker mark for held names without a bar
        if sym not in closes and sym in positions and positions[sym].current_price > 0:
            closes[sym] = positions[sym].current_price

    sleeve_usd: dict[str, dict[str, float]] = {}
    constraint_msgs: list[str] = []
    for s in live:
        prev = ledger.get(s.id, {})
        if s in active:
            assert fts is not None
            strat = signals.build_strategy(fts, s.version.alpha_source, s.version.finstrat_config)
            w = signals.sleeve_weights(strat, signal_day, universe=s.version.tickers)
            ramp = min(1.0, (s.runs_completed + 1) / max(1, s.ramp_days))
            usd = {k: v * s.weight * ramp * book_capital for k, v in w.items()}
            usd, msgs = _apply_sleeve_constraints(usd, s, fts, signal_day, closes, prev)
            sleeve_usd[s.id] = usd
            constraint_msgs.extend(msgs)
        elif s.status is SleeveStatus.PAUSED or s.id not in trading:  # hold current recorded shares
            sleeve_usd[s.id] = {k: q * closes.get(k, 0.0) for k, q in prev.items()}
        else:  # draining → flat
            sleeve_usd[s.id] = {}

    sleeve_usd, msgs = _replace_untradable(sleeve_usd, {s.id: ledger.get(s.id, {}) for s in active}, closes, broker)
    constraint_msgs.extend(msgs)
    sleeve_usd, msgs = _drop_unborrowable(sleeve_usd, (s.id for s in active), broker)
    constraint_msgs.extend(msgs)
    proposed = sum_target_maps(list(sleeve_usd.values()))
    universe = sorted(set(proposed) | held)
    missing_px = [k for k in universe if closes.get(k, 0.0) <= 0]
    if missing_px:
        raise signals.StaleDataError(f"no price for {missing_px[:10]}")

    rc = _risk_cfg(book, cfg)
    engine = PortfolioRiskEngine(
        RiskVetConfig(
            max_gross_fraction_of_equity=book.capital_fraction,
            max_single_name_fraction=rc["max_single_name_fraction"],
        )
    )
    current_usd = {k: positions[k].market_value for k in universe if k in positions}
    vet = engine.vet(
        proposed,
        current_usd=current_usd,
        equity_usd=equity,
        universe=universe,
        buying_power_usd=acct.buying_power,
    )

    sleeve_rows: list[dict[str, Any]] = []
    net_float: dict[str, float] = dict.fromkeys(universe, 0.0)
    fixed: dict[str, float] = {}
    for s in live:
        prev = ledger.get(s.id, {})
        usd = sleeve_usd.get(s.id, {})
        for sym in sorted(set(usd) | set(prev)):
            raw = usd.get(sym, 0.0)
            scale = vet.targets_vetted[sym] / proposed[sym] if proposed.get(sym) else 1.0
            t_usd = raw * scale if s in active else raw
            t_sh = t_usd / closes[sym]
            net_float[sym] += t_sh
            if s not in active:
                fixed[sym] = fixed.get(sym, 0.0) + t_sh
            sleeve_rows.append(
                {
                    "sleeve_id": s.id,
                    "symbol": sym,
                    "target_usd": t_usd,
                    "target_shares": t_sh,
                    "prev_shares": float(prev.get(sym, 0.0)),
                }
            )

    settled = {k: positions[k].qty for k in universe if k in positions}
    target_shares, position_fit = fit_positions(
        net_float, fixed, closes, fts,
        signal_day=signal_day, held=settled, max_usd=rc["max_single_name_fraction"] * equity,
    )
    _settle_rounding(sleeve_rows, (s.id for s in active), target_shares)
    wb: dict[str, float] = {}
    ws: dict[str, float] = {}
    for o in broker.open_orders():
        if o.symbol in target_shares:
            rem = o.qty - o.filled_qty
            working = wb if o.side == OrderSide.BUY else ws
            working[o.symbol] = working.get(o.symbol, 0.0) + rem
    deltas = required_delta_shares(target_shares, settled, wb, ws, universe)

    orders: list[OrderIntent] = []
    for sym in universe:
        q = int(round(deltas[sym]))
        if q == 0:
            continue
        orders += symbol_orders(
            sym, q, target_shares[sym], settled=settled.get(sym, 0.0), working=(wb.get(sym, 0.0), ws.get(sym, 0.0)),
            coid=client_order_id(book.id, plan.fill.day, sym, plan.mode), price=closes[sym],
        )

    return BookPlan(
        equity=equity,
        book_capital=book_capital,
        sleeve_rows=sleeve_rows,
        target_shares=target_shares,
        orders=orders,
        position_fit=position_fit,
        flags=list(vet.flags),
        messages=[*constraint_msgs, *vet.messages],
    )


def submit_book(  # noqa: PLR0913
    store: PostgresLiveStore,
    broker: Broker,
    book: Book,
    plan: SessionPlan,
    run_id: str,
    *,
    cfg: RunnerConfig,
    load_fin_ts: FinTsLoader,
) -> dict[str, Any]:
    """Plan, persist targets, submit auction orders through the guarded broker; mark run ``submitted``."""
    acct = broker.account()
    hwm = check_equity_guards(book, acct.equity, cfg)
    store.update_book_equity(book.id, equity=acct.equity, hwm=hwm)

    sleeves = store.list_sleeves(book.id)
    ledger = store.get_sleeve_positions(book.id)
    bp = plan_book(book, sleeves, ledger, broker, plan, cfg=cfg, load_fin_ts=load_fin_ts)
    store.save_sleeve_targets(run_id, bp.sleeve_rows)

    rejections: list[str] = []
    for o in bp.orders:
        if o.after_close:
            store.upsert_order(
                OrderRow(run_id, o.client_order_id, o.symbol, o.side, o.qty, WAITING, signal_price=o.signal_price)
            )
            continue
        try:
            v = broker.submit_auction(
                plan.mode, symbol=o.symbol, side=o.side, qty=o.qty, client_order_id=o.client_order_id
            )
            store.upsert_order(
                OrderRow(
                    run_id, o.client_order_id, o.symbol, o.side, o.qty, v.status, alpaca_id=v.alpaca_id,
                    signal_price=o.signal_price,
                )
            )
        except KillSwitchEngaged:
            raise
        except Exception as exc:  # noqa: BLE001 — record and keep going; halt below if too many
            rejections.append(f"{o.symbol}: {exc}")
            store.upsert_order(
                OrderRow(
                    run_id, o.client_order_id, o.symbol, o.side, o.qty, "rejected", error=str(exc),
                    signal_price=o.signal_price,
                )
            )

    store.increment_sleeve_runs(
        [s.id for s in sleeves if s.status is SleeveStatus.ACTIVE and s.version.execution_mode is plan.mode]
    )
    summary = {**bp.summary(), "rejections": rejections}
    store.update_run(run_id, status=RunStatus.SUBMITTED, equity=acct.equity, detail=summary)
    if len(rejections) >= _risk_cfg(book, cfg)["max_rejections"]:
        raise AutoHalt(f"{len(rejections)} order rejections in run {run_id}")
    return summary


def allocate_fills(
    targets: Sequence[Mapping[str, Any]], net_fill_by_symbol: Mapping[str, float]
) -> dict[str, dict[str, float]]:
    """New sleeve ledgers: ``prev + share of fill``.

    When the fill equals the sum of sleeve requests, each sleeve gets exactly its request
    (internal crosses between sleeves net out without a broker trade); otherwise the fill is
    split in proportion to requests.
    """
    by_sym: dict[str, dict[str, float]] = {}
    prev: dict[str, dict[str, float]] = {}
    for r in targets:
        sid, sym = str(r["sleeve_id"]), str(r["symbol"])
        by_sym.setdefault(sym, {})[sid] = float(r["target_shares"]) - float(r["prev_shares"])
        prev.setdefault(sid, {})[sym] = float(r["prev_shares"])
    out: dict[str, dict[str, float]] = {sid: dict(m) for sid, m in prev.items()}
    for sym, req in by_sym.items():
        fill = float(net_fill_by_symbol.get(sym, 0.0))
        alloc = req if abs(fill - sum(req.values())) < 1e-6 else allocate_proportional_by_request(fill, req)
        for sid, q in alloc.items():
            out[sid][sym] = out[sid].get(sym, 0.0) + q
    return out


def _base_id(o: OrderRow) -> str:
    """Id of the order that ``o`` belongs to, without its completion round."""
    return _COMPLETION.sub("", o.client_order_id)


def _is_completion(o: OrderRow) -> bool:
    return _base_id(o) != o.client_order_id


def _in_auction(o: OrderRow) -> bool:
    return not _is_completion(o) and not o.client_order_id.endswith(REVERSAL_SUFFIX)


def execution_quality(orders: Sequence[OrderRow], views: Sequence[tuple[OrderRow, OrderView]]) -> dict[str, Any]:
    """Fill rate, rejects and slippage of a run, completion orders included.

    ``auction_fill_rate`` counts the auction alone. ``slippage_bps`` is the value-weighted cost of the fills against
    the price each order was sized on (positive = worse than the signal price). In ``open`` mode it contains the
    overnight move.
    """
    wanted = [o for o in orders if not _is_completion(o)]
    ordered = sum(o.qty for o in wanted)
    by_symbol: dict[str, float] = {}
    for o in wanted:
        by_symbol[o.symbol] = by_symbol.get(o.symbol, 0.0) + o.qty
    filled: dict[str, float] = {}
    auction = cost = value = 0.0
    for o, v in views:
        filled[o.symbol] = filled.get(o.symbol, 0.0) + v.filled_qty
        auction += v.filled_qty if _in_auction(o) else 0.0
        if o.signal_price and v.filled_avg_price and v.filled_qty:
            sign = 1.0 if o.side is OrderSide.BUY else -1.0
            cost += sign * (v.filled_avg_price - o.signal_price) * v.filled_qty
            value += o.signal_price * v.filled_qty
    return {
        "orders": len(wanted),
        "rejected": sum(o.status == "rejected" for o in orders) + sum(v.status == "rejected" for _, v in views),
        "unfilled": sorted(s for s, q in by_symbol.items() if filled.get(s, 0.0) < q),
        "fill_rate": sum(filled.values()) / ordered if ordered else None,
        "auction_fill_rate": auction / ordered if ordered else None,
        "slippage_bps": 1e4 * cost / value if value else None,
    }


def _refresh_orders(
    store: PostgresLiveStore, broker: Broker, orders: Sequence[OrderRow]
) -> list[tuple[OrderRow, OrderView]]:
    """Store the broker's current state of every order that reached it."""
    views: list[tuple[OrderRow, OrderView]] = []
    for o in orders:
        if o.status in ("rejected", WAITING) and not o.alpaca_id:
            continue
        v = broker.order_by_client_id(o.client_order_id)
        if v is None:
            continue
        store.upsert_order(
            replace(
                o, status=v.status, alpaca_id=v.alpaca_id, filled_qty=v.filled_qty, filled_avg_price=v.filled_avg_price
            )
        )
        views.append((o, v))
    return views


def complete_basket(store: PostgresLiveStore, broker: Broker, run: Run, *, rounds: int) -> list[str]:
    """Send day market orders for what is still unfilled, at most ``rounds`` times per order; returns the symbols.

    Only expired and rejected orders count: a cancelled one was stopped by the operator or the kill switch.
    """
    tries: dict[str, list[OrderRow]] = {}
    for o in store.list_orders(run.id):
        tries.setdefault(_base_id(o), []).append(o)
    sent: list[str] = []
    for base, rows in tries.items():
        o = next((r for r in rows if r.client_order_id == base), None)
        if o is None or len(rows) > rounds or any(r.status not in ("expired", "rejected") for r in rows):
            continue
        left = o.qty - int(sum(r.filled_qty for r in rows))
        if left <= 0:
            continue
        row = replace(
            o, client_order_id=f"{base}-{len(rows) + 1}", qty=left,
            alpaca_id=None, filled_qty=0.0, filled_avg_price=None, error=None,
        )
        _send_market(store, broker, row)
        sent.append(o.symbol)
    return sent


def open_reversals(store: PostgresLiveStore, broker: Broker, run: Run) -> list[str]:
    """Open the other side of the positions the auction closed, as day market orders; returns the symbols."""
    waiting = [o for o in store.list_orders(run.id) if o.status == WAITING]
    held = {p.symbol for p in broker.positions()} if waiting else set()
    ready = [o for o in waiting if o.symbol not in held]
    for o in ready:
        _send_market(store, broker, o)
    return [o.symbol for o in ready]


def _send_follow_ups(store: PostgresLiveStore, broker: Broker, run: Run, rounds: int) -> dict[str, list[str]]:
    """Next step after the auction, as run detail: first complete the basket, then open reversed positions."""
    sent = complete_basket(store, broker, run, rounds=rounds)
    if sent:
        return {"completed_after_auction": sorted({*run.detail.get("completed_after_auction", []), *sent})}
    sent = open_reversals(store, broker, run)
    return {"reversed_after_auction": sent} if sent else {}


def _drop_waiting(store: PostgresLiveStore, orders: Iterable[OrderRow]) -> None:
    for o in orders:
        if o.status == WAITING:
            store.upsert_order(replace(o, status="canceled", error="not sent; the next run opens this side"))


def _send_market(store: PostgresLiveStore, broker: Broker, row: OrderRow) -> None:
    try:
        v = broker.submit_market(symbol=row.symbol, side=row.side, qty=row.qty, client_order_id=row.client_order_id)
        store.upsert_order(replace(row, status=v.status, alpaca_id=v.alpaca_id))
    except KillSwitchEngaged:
        raise
    except Exception as exc:  # noqa: BLE001 — one bad symbol must not leave the others incomplete
        _log.warning("order %s rejected: %s", row.client_order_id, exc)
        store.upsert_order(replace(row, status="rejected", error=str(exc)))


def reconcile_book(  # noqa: PLR0913
    store: PostgresLiveStore, broker: Broker, book: Book, run: Run, *, cfg: RunnerConfig, now: datetime, session: Session
) -> dict[str, Any] | None:
    """After the auction: complete the basket, record fills, update sleeve ledgers, verify them against Alpaca.

    ``None`` while orders are still working; the next tick looks again.
    """
    if not store.claim_reconcile(run.id):
        return None
    try:
        return _reconcile_claimed(store, broker, book, run, cfg=cfg, now=now, session=session)
    except AutoHalt:
        raise
    except Exception:
        # Give the claim back: the steps are idempotent and a run left "reconciling" would block the book for good.
        store.update_run(run.id, status=RunStatus.SUBMITTED)
        raise


def _reconcile_claimed(  # noqa: PLR0913
    store: PostgresLiveStore, broker: Broker, book: Book, run: Run, *, cfg: RunnerConfig, now: datetime, session: Session
) -> dict[str, Any] | None:
    orders = store.list_orders(run.id)
    views = _refresh_orders(store, broker, orders)
    can_complete = now < session.close - cfg.stop_completing_before_close
    pending = [(o, v) for o, v in views if v.status not in TERMINAL_ORDER_STATES]
    if pending:
        for o, v in pending:
            if not can_complete and not _in_auction(o):
                broker.cancel(v.alpaca_id)
        store.update_run(run.id, status=RunStatus.SUBMITTED, detail={"pending_orders": [o.symbol for o, _ in pending]})
        return None
    if run.mode is ExecutionMode.OPEN and can_complete:
        sent = _send_follow_ups(store, broker, run, cfg.completion_rounds)
        if sent:
            _log.info("run %s: sent after the auction: %s", run.id, sent)
            store.update_run(run.id, status=RunStatus.SUBMITTED, detail=sent)
            return None
    _drop_waiting(store, orders)

    net_fill: dict[str, float] = {}
    for o, v in views:
        signed = v.filled_qty if o.side is OrderSide.BUY else -v.filled_qty
        net_fill[o.symbol] = net_fill.get(o.symbol, 0.0) + signed
    ledgers = allocate_fills(store.list_sleeve_targets(run.id), net_fill)
    positions = {p.symbol: p for p in broker.positions()}
    for sid, shares in ledgers.items():
        store.set_sleeve_positions(sid, shares)
        mv = sum(q * positions[sym].current_price for sym, q in shares.items() if sym in positions)
        store.save_snapshot(sid, run.session_date, mv)

    mismatches = position_drift(store.get_sleeve_positions(book.id).values(), positions, cfg.position_tolerance_shares)
    detail = {
        "fills": net_fill, "mismatches": mismatches, "execution": execution_quality(orders, views), "pending_orders": []
    }
    store.update_run(run.id, status=RunStatus.RECONCILED, detail=detail)
    if detail["execution"]["unfilled"]:
        send_alert(f"{run.session_date} basket incomplete, the next run trades the rest: {detail['execution']['unfilled']}")
    if mismatches:
        raise AutoHalt(f"sleeve ledger != broker positions for {sorted(mismatches)[:10]}")
    return detail


def position_drift(
    ledgers: Iterable[Mapping[str, float]], positions: Mapping[str, PositionView], tolerance: float
) -> dict[str, dict[str, float]]:
    """Symbols whose summed sleeve ledgers differ from the broker by more than ``tolerance`` shares."""
    tracked = sum_target_maps(list(ledgers))
    held = {sym: positions[sym].qty if sym in positions else 0.0 for sym in tracked}
    return {
        sym: {"ledger": q, "broker": held[sym]} for sym, q in tracked.items() if abs(q - held[sym]) > tolerance
    }


def _alert(result: Mapping[str, Any]) -> None:
    errors = {name: b["error"] for name, b in result.get("books", {}).items() if "error" in b}
    if "error" in result:
        errors["tick"] = result["error"]
    if errors:
        send_alert("; ".join(f"{k}: {v}" for k, v in errors.items()))


def send_alert(text: str) -> None:
    """POST ``text`` to ``SHUNYA_LIVE_ALERT_URL`` (Slack-style ``{"text": ...}`` body), if configured."""
    url = os.environ.get("SHUNYA_LIVE_ALERT_URL", "").strip()
    if not url:
        return
    body = json.dumps({"text": f"shunya-live: {text[:2000]}"})
    req = urllib.request.Request(url, data=body.encode(), headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5).close()  # noqa: S310 — operator-configured URL
    except Exception as exc:  # noqa: BLE001 — alerting must not fail the tick
        _log.warning("alert failed: %s", exc)


def _ping_heartbeat() -> None:
    url = os.environ.get("SHUNYA_LIVE_HEARTBEAT_URL", "").strip()
    if not url:
        return
    try:
        urllib.request.urlopen(url, timeout=5).close()  # noqa: S310 — operator-configured URL
    except Exception as exc:  # noqa: BLE001 — monitoring ping must not fail the tick
        _log.warning("heartbeat ping failed: %s", exc)


def _reconcile_due(  # noqa: PLR0913
    store: PostgresLiveStore, broker: Broker, book: Book, now: datetime, cfg: RunnerConfig, sessions: Mapping[date, Session]
) -> bool | None:
    """Reconcile every submitted run whose auction is over; ``None`` when none was due."""
    done: bool | None = None
    for run in store.list_runs(book_id=book.id, status=RunStatus.SUBMITTED):
        sess = sessions.get(run.session_date)
        if sess is not None and now >= reconcile_time(sess, run.mode, cfg):
            done = reconcile_book(store, broker, book, run, cfg=cfg, now=now, session=sess) is not None
    return done


def _submit_due(  # noqa: PLR0913
    store: PostgresLiveStore,
    broker: Broker,
    book: Book,
    plan: SessionPlan,
    *,
    cfg: RunnerConfig,
    load_fin_ts: FinTsLoader,
) -> dict[str, Any]:
    """Claim and submit the book's run for ``plan``, unless an older run still has to be reconciled."""
    unreconciled = [
        r.session_date.isoformat()
        for st in (RunStatus.SUBMITTED, RunStatus.RECONCILING)
        for r in store.list_runs(book_id=book.id, status=st)
        if (r.session_date, r.mode) != (plan.fill.day, plan.mode)
    ]
    if unreconciled:  # ledger would be stale; wait for reconcile
        return {"blocked_by_unreconciled": unreconciled}
    run_id = store.claim_run(book_id=book.id, session_date=plan.fill.day, signal_date=plan.signal.day, mode=plan.mode)
    if run_id is None:
        return {}
    try:
        return {"submitted": submit_book(store, broker, book, plan, run_id, cfg=cfg, load_fin_ts=load_fin_ts)["n_orders"]}
    except Exception as exc:
        late_bars = plan.mode is ExecutionMode.CLOSE and isinstance(exc, signals.StaleDataError)
        # Late bars fail before any order is sent, so waiting for them must not use up the run's attempts.
        store.update_run(
            run_id, status=RunStatus.FAILED, error=str(exc)[:2000], detail={"attempts": 0} if late_bars else None
        )
        if late_bars:
            # A late pre-close bar is normal; the next tick retries, and missing the auction trades nothing.
            raise RuntimeError(f"pre-close bars not ready: {exc}") from exc
        raise


def tick(  # noqa: C901
    store: PostgresLiveStore,
    broker: Broker,
    *,
    now: datetime | None = None,
    cfg: RunnerConfig = RunnerConfig(),
    load_fin_ts: FinTsLoader,
) -> dict[str, Any]:
    """One scheduler firing: reconcile due runs, then submit each mode that is inside its window. Idempotent."""
    now = now or datetime.now(UTC)
    result: dict[str, Any] = {"now": now.isoformat(), "books": {}}
    try:
        ctl = read_control(store)
        if ctl.halted:
            result["status"] = TickStatus.HALTED
            return result
        plans = {mode: plan_sessions(broker, now, mode) for mode in ExecutionMode}
        result["windows"] = {}
        due: list[SessionPlan] = []
        for mode, plan in plans.items():
            start, end = plan.submit_window(cfg)
            if start <= now < end:
                due.append(plan)
            result["windows"][mode.value] = {
                "signal_date": plan.signal.day.isoformat(),
                "session_date": plan.fill.day.isoformat(),
                "start": start.isoformat(),
                "end": end.isoformat(),
                "open": start <= now < end,
            }
        sessions = {s.day: s for s in broker.sessions(now.date() - timedelta(days=10), now.date())}
        for book in store.list_books(active_only=True):
            br: dict[str, Any] = {}
            result["books"][book.name] = br
            try:
                reconciled = _reconcile_due(store, broker, book, now, cfg, sessions)
                if reconciled is not None:
                    br["reconciled"] = reconciled
                modes = {s.version.execution_mode for s in store.list_sleeves(book.id)}
                for plan in due:
                    if plan.mode in modes:
                        br.update(_submit_due(store, broker, book, plan, cfg=cfg, load_fin_ts=load_fin_ts))
            except KillSwitchEngaged as exc:
                br["error"] = f"kill switch engaged mid-run: {exc}"
            except (AutoHalt, signals.StaleDataError) as exc:
                br["error"] = f"auto-halt: {exc}"
                engage_kill(store, broker, level=KillLevel.CANCEL, reason=f"auto: {exc}", actor="runner")
            except Exception as exc:  # noqa: BLE001 — one book must not block the others
                _log.exception("book %s failed", book.name)
                br["error"] = str(exc)
        result["status"] = (
            TickStatus.ERROR if any("error" in b for b in result["books"].values()) else TickStatus.OK
        )
        return result
    except Exception as exc:  # noqa: BLE001 — a tick always reports a status and heartbeats
        _log.exception("tick failed")
        result["status"] = TickStatus.ERROR
        result["error"] = str(exc)
        return result
    finally:
        try:
            store.write_heartbeat(result.get("status", TickStatus.ERROR))
            if result.get("status") in (TickStatus.OK, TickStatus.HALTED):
                _ping_heartbeat()
            _alert(result)
        except Exception:  # noqa: BLE001 — best effort after the tick
            _log.exception("heartbeat write failed")
