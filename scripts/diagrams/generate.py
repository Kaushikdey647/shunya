#!/usr/bin/env python3
"""Generate docs/diagram.drawio and docs/diagrams/*.svg from curated YAML models.

Usage (repo root):
  uv run python scripts/diagrams/generate.py
  uv run python scripts/diagrams/generate.py --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

# Allow running as `python scripts/diagrams/generate.py` without a package install.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from check_model import check_page  # noqa: E402
from drawio_emit import emit_drawio  # noqa: E402
from layout import layout_page  # noqa: E402
from svg_emit import emit_svg  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "docs" / "diagrams" / "model"
SVG_DIR = ROOT / "docs" / "diagrams"
DRAWIO_PATH = ROOT / "docs" / "diagram.drawio"

PAGE_FILES = [
    "alpha-and-backtest.yaml",
    "data-layer.yaml",
    "live-trading.yaml",
    "api-and-workers.yaml",
]


def load_pages() -> list[dict]:
    pages = []
    for name in PAGE_FILES:
        path = MODEL_DIR / name
        if not path.is_file():
            raise SystemExit(f"missing model: {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "id" not in raw or "nodes" not in raw:
            raise SystemExit(f"invalid model: {path}")
        pages.append(raw)
    return pages


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate symbols/edges against the codebase; do not write artifacts",
    )
    args = parser.parse_args()

    pages = load_pages()
    errors: list[str] = []
    for raw in pages:
        errors.extend(check_page(raw))
    if errors:
        print("diagram model check failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    if args.check:
        print(f"ok: {len(pages)} pages, symbols resolve")
        return 0

    laid = [layout_page(raw) for raw in pages]
    DRAWIO_PATH.write_text(emit_drawio(laid), encoding="utf-8")
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    for page in laid:
        out = SVG_DIR / f"{page.id}.svg"
        out.write_text(emit_svg(page), encoding="utf-8")
        print(f"wrote {out.relative_to(ROOT)}")
    print(f"wrote {DRAWIO_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
