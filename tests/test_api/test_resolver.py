from __future__ import annotations

from api.resolver import resolve_alpha


def test_resolve_sma_ratio_alpha(example_alpha_module: str) -> None:
    fn = resolve_alpha(example_alpha_module)
    assert callable(fn)
    # Smoke: would need real finTs context to call; module import is enough here.
