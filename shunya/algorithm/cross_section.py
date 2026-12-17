"""
Cross-sectional helpers (WorldQuant Brain–style) across equities.

Every function works along the **last axis**: ``(n_stocks,)`` is one cross-section,
``(time, n_stocks)`` is one cross-section per row, computed independently (no
statistics are pooled across rows, so a panel call is causal). Only finite values
enter the statistics.

Pure transforms use :func:`jax.jit` (with static hyperparameters where useful) so
repeated calls amortize XLA compilation.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.ops import segment_sum

_EPS = 1e-12


@partial(jax.jit, static_argnames=("eps",))
def zscore(x: jnp.ndarray, *, eps: float = _EPS) -> jnp.ndarray:
    """
    Cross-sectional z-score: ``(x - mean) / (std + eps)`` per row.
    Uses ``nanmean`` / ``nanstd``; non-finite inputs or zero std yield 0 on that coordinate.
    """
    x = jnp.asarray(x, dtype=jnp.float32)
    finite = jnp.isfinite(x)
    xf = jnp.where(finite, x, jnp.nan)
    mu = jnp.nanmean(xf, axis=-1, keepdims=True)
    std = jnp.nanstd(xf, axis=-1, keepdims=True)
    use = finite & jnp.isfinite(mu) & jnp.isfinite(std) & (std > eps)
    out = jnp.where(use, (x - mu) / (std + eps), 0.0)
    return out.astype(jnp.float32)


@partial(jax.jit, static_argnames=("target", "eps"))
def scale(x: jnp.ndarray, *, target: float = 1.0, eps: float = _EPS) -> jnp.ndarray:
    """
    Cross-sectional gross scaling to ``sum(abs(out)) == target`` per row when possible.

    Non-finite inputs are treated as zero contribution. If a row's gross exposure is
    below ``eps``, that row is all zero.
    """
    x = jnp.asarray(x, dtype=jnp.float32)
    clean = jnp.where(jnp.isfinite(x), x, 0.0)
    gross = jnp.sum(jnp.abs(clean), axis=-1, keepdims=True)
    t = jnp.asarray(target, dtype=jnp.float32)
    return jnp.where(gross > eps, clean / jnp.where(gross > eps, gross, 1.0) * t, 0.0).astype(
        jnp.float32
    )


@jax.jit
def sign(x: jnp.ndarray) -> jnp.ndarray:
    """
    Elementwise sign in ``{-1, 0, 1}`` (non-finite inputs map to ``0``).
    """
    x = jnp.asarray(x, dtype=jnp.float32)
    return jnp.where(jnp.isfinite(x), jnp.sign(x), 0.0).astype(jnp.float32)


@partial(jax.jit, static_argnames=("tail",))
def _winsorize_jit(x: jnp.ndarray, tail: float) -> jnp.ndarray:
    finite = jnp.isfinite(x)
    xf = jnp.where(finite, x, jnp.nan)
    lo = jnp.nanquantile(xf, tail, axis=-1, keepdims=True, method="linear")
    hi = jnp.nanquantile(xf, 1.0 - tail, axis=-1, keepdims=True, method="linear")
    return jnp.where(finite, jnp.clip(x, lo, hi), 0.0).astype(jnp.float32)


def winsorize(x: jnp.ndarray, tail: float) -> jnp.ndarray:
    """
    Symmetric winsorization (BRAIN-style **truncation** on the cross-section).

    Clips finite values to ``[quantile(tail), quantile(1 - tail)]`` of their row using
    **only** finite inputs for quantiles. Non-finite coordinates become ``0``.

    ``tail`` in ``[0, 0.5)``; ``tail == 0`` returns ``x`` with non-finite → ``0``.
    """
    if tail < 0 or tail >= 0.5:
        raise ValueError(f"tail must be in [0, 0.5), got {tail}")
    x = jnp.asarray(x, dtype=jnp.float32)
    if x.size == 0:
        raise ValueError("winsorize: empty array")
    if tail == 0:
        return jnp.where(jnp.isfinite(x), x, 0.0).astype(jnp.float32)
    return _winsorize_jit(x, float(tail))


@jax.jit
def neutralize_market(s: jnp.ndarray) -> jnp.ndarray:
    """
    Subtract each row's mean over **finite** scores; non-finite → ``0``.

    Dollar-neutral weights after L1 scaling sum to ~0 when multiple finite names exist.
    """
    s = jnp.asarray(s, dtype=jnp.float32)
    finite = jnp.isfinite(s)
    s_f = jnp.where(finite, s, 0.0)
    cnt = jnp.sum(finite, axis=-1, keepdims=True).astype(jnp.float32)
    mu = jnp.where(cnt > 0, jnp.sum(s_f, axis=-1, keepdims=True) / jnp.maximum(cnt, 1.0), 0.0)
    return jnp.where(finite, s - mu, 0.0).astype(jnp.float32)


@partial(jax.jit, static_argnames=("num_groups",))
def neutralize_group_codes(s: jnp.ndarray, codes: jnp.ndarray, num_groups: int) -> jnp.ndarray:
    """
    Demean ``(rows, n)`` scores within each row's groups, given dense int ``codes`` in
    ``[0, num_groups)`` of the same shape. Non-finite scores → ``0`` and are left out of
    the group means.
    """
    s = jnp.asarray(s, dtype=jnp.float32)
    rows, n = s.shape
    seg = (jnp.arange(rows, dtype=jnp.int32)[:, None] * num_groups + codes).reshape(-1)
    finite = jnp.isfinite(s)
    s_f = jnp.where(finite, s, 0.0).reshape(-1)
    counts = segment_sum(finite.reshape(-1).astype(jnp.float32), seg, num_segments=rows * num_groups)
    gsum = segment_sum(s_f, seg, num_segments=rows * num_groups)
    means = jnp.where(counts > 0, gsum / jnp.maximum(counts, 1.0), 0.0)
    return jnp.where(finite, s - means[seg].reshape(rows, n), 0.0).astype(jnp.float32)


def neutralize_groups(s: jnp.ndarray, group_ids: jnp.ndarray) -> jnp.ndarray:
    """
    Demean scores within each group, per row. ``group_ids`` has the shape of ``s``, or
    ``(n,)`` for labels that are the same on every row.

    Labels may be any hashable type; they are mapped to dense indices with
    :func:`numpy.unique`, then demeaned by :func:`neutralize_group_codes`.
    """
    s_j = jnp.asarray(s, dtype=jnp.float32)
    g = np.asarray(group_ids)
    if g.shape != s_j.shape:
        if s_j.ndim == 2 and g.shape == s_j.shape[-1:]:
            g = np.broadcast_to(g, s_j.shape)
        else:
            raise ValueError(f"group_ids shape {g.shape} != scores shape {s_j.shape}")
    if g.size == 0:
        return s_j
    uniq, inv = np.unique(g.reshape(-1), return_inverse=True)
    codes = jnp.asarray(inv.reshape(g.shape), jnp.int32)
    s2 = s_j.reshape(-1, s_j.shape[-1])
    out = neutralize_group_codes(s2, codes.reshape(s2.shape), len(uniq))
    return out.reshape(s_j.shape)


@jax.jit
def rank(x: jnp.ndarray) -> jnp.ndarray:
    """
    Cross-sectional rank per row normalized to approximately ``[0, 1]``, **monotone in**
    ``x``: **smallest** raw value → **0**, **largest** → **1** (ties: stable sort order).

    Therefore ``rank(-x)`` **reverses** who gets high vs low scores. With **distinct**
    values and ``n \\ge 2``, ``rank(-x) = 1 - rank(x)`` elementwise.

    Ranks are taken over the **finite** values only. Non-finite inputs (gaps, warm-up)
    map to ``0.5``, the cross-sectional midpoint, so they carry no signal after market
    neutralization, like :func:`zscore` mapping them to 0. With fewer than two finite
    values every output is ``0.5``.
    """
    x = jnp.asarray(x, dtype=jnp.float32)
    finite = jnp.isfinite(x)
    n_finite = jnp.sum(finite, axis=-1, keepdims=True)
    # Non-finite sort last, so finite values take ranks 0 .. n_finite - 1.
    order = jnp.argsort(jnp.where(finite, x, jnp.inf), axis=-1)
    ranks = jnp.argsort(order, axis=-1).astype(jnp.float32)
    scaled = ranks / jnp.maximum(n_finite - 1, 1).astype(jnp.float32)
    return jnp.where(finite & (n_finite > 1), scaled, 0.5).astype(jnp.float32)
