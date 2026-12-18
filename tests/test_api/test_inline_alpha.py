from __future__ import annotations

import pytest

from shunya.algorithm.inline_alpha import resolve_alpha_from_source
from shunya.algorithm.alpha_context import AlphaContext
from shunya.algorithm.alpha_source_wrap import wrap_alpha_body
import jax.numpy as jnp


def test_resolve_from_wrapped_canonical() -> None:
    src = wrap_alpha_body("return cs.rank(ctx.close)")
    fn = resolve_alpha_from_source(src)
    n = 3
    t = 5
    zero = jnp.zeros((t, n), dtype=jnp.float32)
    ctx = AlphaContext(
        open=zero, high=zero, low=zero, close=zero, volume=zero, features=None
    )
    out = fn(ctx)
    assert out.shape == (t, n)
    src = """
import jax.numpy as jnp

def alpha(ctx):
    return ctx.cs.rank(ctx.close)
"""
    fn = resolve_alpha_from_source(src)
    n = 3
    t = 5
    zero = jnp.zeros((t, n), dtype=jnp.float32)
    ctx = AlphaContext(
        open=zero, high=zero, low=zero, close=zero, volume=zero, features=None
    )
    out = fn(ctx)
    assert out.shape == (t, n)


def test_resolve_missing_alpha() -> None:
    with pytest.raises(ValueError, match="must define.*alpha"):
        resolve_alpha_from_source("x = 1\n")


def test_resolve_syntax_error() -> None:
    with pytest.raises(ValueError, match="syntax"):
        resolve_alpha_from_source("def oops(")


def test_resolve_alpha_not_callable() -> None:
    with pytest.raises(ValueError, match="callable"):
        resolve_alpha_from_source("alpha = 3\n")

