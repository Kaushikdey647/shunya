"""Package layering contracts from ``[tool.importlinter]`` in ``pyproject.toml``."""

from pathlib import Path

from importlinter.cli import lint_imports


def test_import_contracts_kept(monkeypatch) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    assert lint_imports(no_cache=True) == 0
