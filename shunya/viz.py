"""Matplotlib plots for panels and backtest results (install the ``viz`` extra)."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from shunya.algorithm.finbt_results import FinBTResults
from shunya.data.fints import FinTs

_OHLCV_EXCLUDE_CORR = frozenset({"Open", "High", "Low", "Close", "Adj Close", "Volume"})


def _require_rows(fts: FinTs) -> None:
    if fts.df is None or fts.df.empty:
        raise ValueError("FinTs panel is empty; nothing to plot.")


def plot_correlation_heatmap(  # noqa: PLR0913
    fts: FinTs,
    *,
    columns: Sequence[str] | None = None,
    title: str = "S&P 500 Universe — Stationary Feature Correlation Matrix",
    save_path: str | None = "chart_correlation_heatmap.png",
    figsize: tuple[float, float] = (11, 9),
    show: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """Pearson correlation matrix as a masked seaborn heatmap; works in Jupyter."""
    _require_rows(fts)

    numeric = fts.df.select_dtypes(include=[np.number])
    if columns is None:
        use_cols = [c for c in numeric.columns if c not in _OHLCV_EXCLUDE_CORR]
    else:
        missing = [c for c in columns if c not in fts.df.columns]
        if missing:
            raise KeyError(f"Unknown columns: {missing}")
        use_cols = list(columns)

    if not use_cols:
        raise ValueError("No columns left for correlation.")

    sample = fts.df.loc[:, use_cols].dropna(how="any")
    if sample.empty:
        raise ValueError("All rows dropped after NA removal; cannot compute correlation.")

    corr = sample.corr()
    fig, ax = plt.subplots(figsize=figsize)
    mask = np.triu(np.ones_like(corr, dtype=bool))

    sns.heatmap(
        corr,
        mask=mask,
        ax=ax,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8},
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
    )
    ax.set_title(title, pad=14)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig, ax

def plot_component_returns(  # noqa: C901, PLR0913
    fts: FinTs,
    *,
    title: str = "Normalized close by component (start = 1)",
    save_path: str | None = None,
    figsize: tuple[float, float] = (12, 6),
    show: bool = True,
    legend: bool = False,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot each ticker's Close / first Close on shared axes.

    Set ``legend=True`` to show per-ticker labels (many names clutter small figures).
    Pass ``ax`` to draw into an existing axes (e.g. subplot); ``figsize`` is ignored then.
    """
    _require_rows(fts)
    if "Close" not in fts.df.columns:
        raise KeyError("Column 'Close' is required.")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    if isinstance(fts.df.index, pd.MultiIndex):
        level_tickers = fts.df.index.get_level_values(0).unique()
        for ticker in level_tickers:
            sub = fts.df.xs(ticker, level=0, drop_level=True)
            if sub.empty:
                continue
            close = sub["Close"].sort_index()
            denom = close.iloc[0]
            if not np.isfinite(float(denom)) or float(denom) == 0.0:
                continue
            norm = close / float(denom)
            norm.plot(ax=ax, label=str(ticker) if legend else None, legend=False)
    else:
        label = fts.ticker_list[0] if len(fts.ticker_list) == 1 else "Close"
        close = fts.df["Close"].sort_index()
        denom = close.iloc[0]
        if not np.isfinite(float(denom)) or float(denom) == 0.0:
            raise ValueError("First Close is missing or zero; cannot normalize.")
        norm = close / float(denom)
        norm.plot(ax=ax, label=label if legend else None, legend=False)

    ax.set_title(title, pad=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Normalized close")
    if legend:
        ax.legend(loc="best", framealpha=0.9, ncol=2, fontsize=7)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig, ax


def plot_backtest(results: FinBTResults, *, include_pre_execution: bool = False, show: bool = True) -> plt.Figure:
    """Equity, drawdown and a metrics panel as one matplotlib figure (returned)."""
    out = results.to_dict(include_pre_execution=include_pre_execution)
    equity = out["equity_curve"]
    metrics = out["metrics"]

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [2, 1, 1]})
    ax_eq, ax_dd, ax_tbl = axes

    equity["Equity"].plot(ax=ax_eq, color="C0", linewidth=1.2)
    ax_eq.set_title("Portfolio equity")
    ax_eq.set_ylabel("Value")
    ax_eq.grid(True, alpha=0.3)

    equity["DrawdownPct"].plot(ax=ax_dd, color="C3", linewidth=1.0)
    ax_dd.set_title("Drawdown (%)")
    ax_dd.set_ylabel("%")
    ax_dd.grid(True, alpha=0.3)

    ax_tbl.axis("off")
    lines = [
        f"End equity: {metrics['end_value']:,.2f}",
        f"Total return: {metrics['total_return_pct']:.2f}%",
        f"Avg return per bar: {metrics['avg_daily_return_pct']:.4f}%",
        f"Max drawdown: {metrics['max_drawdown_pct']:.2f}%",
        f"Sharpe (annualized): {metrics['sharpe_ratio']}",
        f"Bar spec: {metrics['bar_unit']} x{metrics['bar_step']}",
        f"Avg turnover: {metrics['avg_turnover_pct']:.2f}%",
        f"Top-name gross share: {metrics['top_name_gross_share_pct']:.2f}%",
    ]
    if metrics["execution_start"] is not None:
        lines.append(f"Execution start: {metrics['execution_start']}")
    ax_tbl.text(0.02, 0.95, "\n".join(lines), transform=ax_tbl.transAxes, va="top", family="monospace")

    plt.tight_layout()
    if show:
        plt.show()
    return fig
