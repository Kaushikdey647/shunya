"""Runs, orders, targets and sleeve ledger aggregate."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from dataclasses import asdict
from typing import Any, cast
from collections.abc import Mapping, Sequence

from sqlalchemy import Integer, and_, delete, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert

from shunya.db.engine import connect
from shunya.db.models import (
    LiveFill,
    LiveOrder,
    LiveRun,
    LiveSleeve,
    LiveSleevePosition,
    LiveSleeveSnapshot,
    LiveSleeveTarget,
)
from shunya.enums import ExecutionMode, RunStatus

from shunya.live.broker import FillView

from .base import LiveStoreBase
from .types import FillMismatch, OrderRow, Run, SleeveTargetRow, SnapshotRow, TradeRow, as_uuid, merge_jsonb, order_from_row, run_from_row


class LedgerStoreMixin(LiveStoreBase):
    """Runs, sleeve targets, broker orders and sleeve positions/snapshots."""

    def claim_run(
        self, *, book_id: str, session_date: date, signal_date: date, mode: ExecutionMode = ExecutionMode.OPEN
    ) -> str | None:
        """Insert a ``running`` row; ``None`` when this book/session/mode is already claimed.

        A ``failed`` run is re-claimed (max 3 attempts), as is a ``running`` row untouched for
        30 minutes (crashed process). Re-submission is safe: deltas net out working orders and
        client order ids are deterministic per book/session/symbol.
        """
        R = LiveRun
        attempts = func.coalesce(R.detail["attempts"].astext.cast(Integer), 1)
        stmt = insert(R).values(
            book_id=as_uuid(book_id),
            session_date=session_date,
            signal_date=signal_date,
            mode=mode,
            status=RunStatus.RUNNING,
            detail={"attempts": 1},
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[R.book_id, R.session_date, R.mode],
            set_={
                "status": RunStatus.RUNNING,
                "error": None,
                "detail": R.detail.op("||")(func.jsonb_build_object("attempts", attempts + 1)),
                "updated_at": func.now(),
            },
            where=or_(
                and_(R.status == RunStatus.FAILED, attempts < 3),
                and_(R.status == RunStatus.RUNNING, R.updated_at < func.now() - timedelta(minutes=30)),
            ),
        )
        r = self._first(stmt.returning(R.id))
        return str(r["id"]) if r else None

    def claim_reconcile(self, run_id: str) -> bool:
        """Atomically move ``submitted`` → ``reconciling``."""
        R = LiveRun
        stmt = (
            update(R)
            .where(R.id == as_uuid(run_id), R.status == RunStatus.SUBMITTED)
            .values(status=RunStatus.RECONCILING, updated_at=func.now())
            .returning(R.id)
        )
        return self._first(stmt) is not None

    def update_run(
        self,
        run_id: str,
        *,
        status: RunStatus,
        error: str | None = None,
        equity: float | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> None:
        """Set status and merge ``detail``."""
        R = LiveRun
        values: dict[str, Any] = {"status": status, "detail": merge_jsonb(R.detail, detail or {}), "updated_at": func.now()}
        if error is not None:
            values["error"] = error
        if equity is not None:
            values["equity"] = equity
        self._execute(update(R).where(R.id == as_uuid(run_id)).values(**values))

    def get_run(self, run_id: str) -> Run | None:
        """One run or ``None``."""
        r = self._first(select(LiveRun.__table__).where(LiveRun.id == as_uuid(run_id)))
        return run_from_row(r) if r else None

    def list_runs(self, *, book_id: str | None = None, status: RunStatus | None = None, limit: int = 30) -> list[Run]:
        """Newest first, optional filters."""
        R = LiveRun
        stmt = select(R.__table__).order_by(R.session_date.desc(), R.created_at.desc()).limit(limit)
        if book_id:
            stmt = stmt.where(R.book_id == as_uuid(book_id))
        if status:
            stmt = stmt.where(R.status == status)
        return [run_from_row(r) for r in self._execute(stmt)]

    def save_sleeve_targets(self, run_id: str, rows: Sequence[Mapping[str, Any]]) -> None:
        """Rows: ``sleeve_id, symbol, target_usd, target_shares, prev_shares``."""
        if not rows:
            return
        stmt = insert(LiveSleeveTarget)
        stmt = stmt.on_conflict_do_update(
            index_elements=[LiveSleeveTarget.run_id, LiveSleeveTarget.sleeve_id, LiveSleeveTarget.symbol],
            set_={c: stmt.excluded[c] for c in ("target_usd", "target_shares", "prev_shares")},
        )
        params = [
            {
                "run_id": as_uuid(run_id),
                "sleeve_id": as_uuid(r["sleeve_id"]),
                "symbol": r["symbol"],
                "target_usd": r["target_usd"],
                "target_shares": r["target_shares"],
                "prev_shares": r["prev_shares"],
            }
            for r in rows
        ]
        self._execute(stmt, params)

    def list_sleeve_targets(self, run_id: str) -> list[SleeveTargetRow]:
        """All sleeve target rows for a run."""
        T = LiveSleeveTarget
        stmt = (
            select(T.sleeve_id, T.symbol, T.target_usd, T.target_shares, T.prev_shares)
            .where(T.run_id == as_uuid(run_id))
            .order_by(T.symbol)
        )
        return cast(list[SleeveTargetRow], [dict(r, sleeve_id=str(r["sleeve_id"])) for r in self._execute(stmt)])

    def upsert_order(self, o: OrderRow) -> None:
        """Insert or update by ``client_order_id``."""
        O = LiveOrder
        stmt = insert(O).values(
            run_id=as_uuid(o.run_id),
            client_order_id=o.client_order_id,
            symbol=o.symbol,
            side=o.side,
            qty=o.qty,
            alpaca_id=o.alpaca_id,
            status=o.status,
            filled_qty=o.filled_qty,
            filled_avg_price=o.filled_avg_price,
            error=o.error,
            signal_price=o.signal_price,
        )
        self._execute(
            stmt.on_conflict_do_update(
                index_elements=[O.client_order_id],
                set_={
                    "alpaca_id": func.coalesce(stmt.excluded.alpaca_id, O.alpaca_id),
                    **{c: stmt.excluded[c] for c in ("status", "filled_qty", "filled_avg_price", "error")},
                    "updated_at": func.now(),
                },
            )
        )

    def list_orders(self, run_id: str) -> list[OrderRow]:
        """Orders of a run."""
        return [
            order_from_row(r)
            for r in self._execute(
                select(LiveOrder.__table__).where(LiveOrder.run_id == as_uuid(run_id)).order_by(LiveOrder.symbol)
            )
        ]

    def last_fill_at(self) -> datetime | None:
        """Time of the newest stored fill."""
        row = self._first(select(func.max(LiveFill.filled_at).label("at")))
        return row["at"] if row else None

    def insert_fills(self, fills: Sequence[FillView]) -> list[FillView]:
        """Append fills; returns those that were not stored yet."""
        if not fills:
            return []
        stmt = insert(LiveFill).values([asdict(f) for f in fills])
        stmt = stmt.on_conflict_do_nothing(index_elements=[LiveFill.id]).returning(LiveFill.id)
        new = {r["id"] for r in self._execute(stmt)}
        return [f for f in fills if f.id in new]

    def list_trades(self, limit: int = 200) -> list[TradeRow]:
        """Fills, newest first, with the order and run they belong to."""
        F, O = LiveFill, LiveOrder
        stmt = (
            select(
                F.id, F.filled_at, F.symbol, F.side, F.qty, F.price, F.alpaca_order_id,
                O.client_order_id, O.run_id, O.signal_price,
            )
            .outerjoin(O, O.alpaca_id == F.alpaca_order_id)
            .order_by(F.filled_at.desc(), F.id)
            .limit(limit)
        )
        rows = [dict(r, run_id=str(r["run_id"]) if r["run_id"] else None) for r in self._execute(stmt)]
        return cast(list[TradeRow], rows)

    def fill_mismatches(self) -> list[FillMismatch]:
        """Orders of reconciled runs whose recorded quantity is not the sum of their fills."""
        O, F = LiveOrder, LiveFill
        filled = func.coalesce(func.sum(F.qty), 0.0)
        stmt = (
            select(O.client_order_id, O.symbol, O.filled_qty.label("recorded_qty"), filled.label("alpaca_qty"))
            .join(LiveRun, LiveRun.id == O.run_id)
            .outerjoin(F, F.alpaca_order_id == O.alpaca_id)
            .where(LiveRun.status == RunStatus.RECONCILED)
            .group_by(O.id)
            .having(func.abs(filled - O.filled_qty) > 1e-6)
            .order_by(O.client_order_id)
        )
        return cast(list[FillMismatch], [dict(r) for r in self._execute(stmt)])

    def get_sleeve_positions(self, book_id: str) -> dict[str, dict[str, float]]:
        """``sleeve_id -> symbol -> shares`` for a book."""
        P = LiveSleevePosition
        stmt = (
            select(P.sleeve_id, P.symbol, P.shares)
            .join(LiveSleeve, LiveSleeve.id == P.sleeve_id)
            .where(LiveSleeve.book_id == as_uuid(book_id))
        )
        out: dict[str, dict[str, float]] = {}
        for r in self._execute(stmt):
            out.setdefault(str(r["sleeve_id"]), {})[r["symbol"]] = float(r["shares"])
        return out

    def set_sleeve_positions(self, sleeve_id: str, shares: Mapping[str, float]) -> None:
        """Replace a sleeve's ledger (zero rows dropped)."""
        P, sid = LiveSleevePosition, as_uuid(sleeve_id)
        rows = [{"sleeve_id": sid, "symbol": s, "shares": float(q)} for s, q in shares.items() if abs(float(q)) > 1e-9]
        with connect(self._dsn) as conn:
            conn.execute(delete(P).where(P.sleeve_id == sid))
            if rows:
                conn.execute(insert(P), rows)

    def save_snapshot(self, sleeve_id: str, session_date: date, market_value: float) -> None:
        """Upsert a sleeve's end-of-run market value."""
        N = LiveSleeveSnapshot
        stmt = insert(N).values(sleeve_id=as_uuid(sleeve_id), session_date=session_date, market_value=market_value)
        self._execute(
            stmt.on_conflict_do_update(
                index_elements=[N.sleeve_id, N.session_date], set_={"market_value": stmt.excluded.market_value}
            )
        )

    def list_snapshots(self, book_id: str, limit: int = 120) -> list[SnapshotRow]:
        """Sleeve market-value history for a book."""
        N = LiveSleeveSnapshot
        stmt = (
            select(N.sleeve_id, N.session_date, N.market_value)
            .join(LiveSleeve, LiveSleeve.id == N.sleeve_id)
            .where(LiveSleeve.book_id == as_uuid(book_id))
            .order_by(N.session_date.desc())
            .limit(limit)
        )
        return cast(list[SnapshotRow], [dict(r, sleeve_id=str(r["sleeve_id"])) for r in self._execute(stmt)])
