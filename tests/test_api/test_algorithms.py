from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from api.alpha_assist import sanitize_metrics_blob
from api.alpha_lint import price_level_warnings
from api.main import create_app
from api.services import algorithms as svc
from shunya.errors import ShunyaError

GOOD = '"""My idea."""\nCONFIG = {"execution_mode": "close"}\nBACKTEST = {"tickers": ["AAPL"], "benchmark": "SPY"}\n\ndef alpha(ctx):\n    return ctx.close / ctx.ts.mean(ctx.close, 20)\n'


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An algorithms folder and an in-memory ``api_alphas`` table."""
    table: dict[str, dict[str, Any]] = {}

    def sync(rows: list[dict[str, Any]]) -> None:
        for r in rows:
            table[r["name"]] = {"id": table.get(r["name"], {}).get("id") or uuid4(), "updated_at": None, **r}

    monkeypatch.setattr(svc, "get_settings", lambda: type("S", (), {"algorithms_dir": tmp_path}))
    monkeypatch.setattr(svc.repo, "sync", sync)
    monkeypatch.setattr(svc.repo, "by_name", lambda names: {n: table[n] for n in names if n in table})
    monkeypatch.setattr(svc.repo, "get", lambda aid: next((r for r in table.values() if str(r["id"]) == aid), None))
    return tmp_path


def _write(folder: Path, name: str, text: str) -> None:
    (folder / name).write_text(text, encoding="utf-8")


def test_only_files_that_define_alpha_are_algorithms(folder: Path) -> None:
    _write(folder, "idea.py", GOOD)
    _write(folder, "helpers.py", "def helper():\n    return 1\n")
    _write(folder, "_draft.py", GOOD)
    _write(folder, "notes.txt", GOOD)
    (idea,) = svc.list_algorithms().algorithms
    assert (idea.name, idea.file, idea.description, idea.error) == ("idea", "idea.py", "My idea.", None)
    assert idea.id and idea.finstrat_config["execution_mode"] == "close"


@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        ("syntax.py", "def alpha(ctx) return 1", "syntax error"),
        ("imports.py", "import nope_not_a_module\n\ndef alpha(ctx): ...", "nope_not_a_module"),
        ("exits.py", "raise SystemExit\n\ndef alpha(ctx): ...", "SystemExit"),
        ("config.py", 'CONFIG = {"decya": 0.5}\n\ndef alpha(ctx): ...', "CONFIG.decya"),
        ("both.py", 'BACKTEST = {"index": "SP100", "tickers": ["A"]}\n\ndef alpha(ctx): ...', "exactly one"),
        ("tier.py", 'BACKTEST = {"tier": "top200"}\n\ndef alpha(ctx): ...', "needs a benchmark"),
        ("size.py", 'BACKTEST = {"tier": "top300", "benchmark": "SPY"}\n\ndef alpha(ctx): ...', "BACKTEST.tier"),
        ("not a name.py", GOOD, "file name"),
    ],
)
def test_broken_files_are_listed_with_the_reason_and_cannot_be_registered(
    folder: Path, name: str, text: str, expected: str
) -> None:
    _write(folder, name, text)
    (a,) = svc.list_algorithms().algorithms
    assert expected in (a.error or "") and a.id is None


def test_edits_apply_to_the_next_run_and_never_fall_back_to_the_old_version(folder: Path) -> None:
    _write(folder, "idea.py", GOOD)
    alpha_id = svc.list_algorithms().algorithms[0].id
    assert alpha_id
    _write(folder, "idea.py", GOOD.replace("20", "50"))
    assert "50" in svc.require_runnable(alpha_id).source_code
    _write(folder, "idea.py", "def alpha(ctx) oops")
    with pytest.raises(ShunyaError, match="syntax error"):
        svc.require_runnable(alpha_id)
    (folder / "idea.py").unlink()
    assert svc.list_algorithms().algorithms == []
    with pytest.raises(ShunyaError, match="no longer in the algorithms folder"):
        svc.require_runnable(alpha_id)
    assert "50" in svc.get_algorithm(alpha_id).source_code  # past results still show their algorithm
    with pytest.raises(ShunyaError) as e:
        svc.get_algorithm("unknown")
    assert e.value.http_status == 404


def test_run_uses_the_settings_in_the_file(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    def enqueue(body: Any) -> Any:
        seen.append(body)
        raise ShunyaError("stop here", code="ALPHA_NOT_FOUND", http_status=418)

    monkeypatch.setattr("api.routers.alphas.enqueue_backtest", enqueue)
    client = TestClient(create_app())
    _write(folder, "idea.py", GOOD)
    _write(folder, "bare.py", "def alpha(ctx): ...")
    by_name = {a["name"]: a["id"] for a in client.get("/alphas").json()["algorithms"]}
    assert client.post(f"/alphas/{by_name['idea']}/backtest").status_code == 418
    assert seen[0].fin_ts.ticker_list == ["AAPL"] and seen[0].benchmark_ticker == "SPY"
    r = client.post(f"/alphas/{by_name['bare']}/backtest")
    assert r.status_code == 422 and "BACKTEST" in r.text


def test_shipped_algorithms_are_valid() -> None:
    root = Path(__file__).resolve().parents[2] / "algorithms"
    files = svc.scan(root)
    assert files and all(a.error is None and a.backtest and not a.warnings for a in files)
    template = svc.read_file(root / "_template.py")
    assert template is not None and template.error is None


def test_assist_backtest_review_no_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    r = TestClient(create_app()).post(
        "/alphas/assist-backtest-review",
        json={"source_code": GOOD, "metrics": {"total_return_pct": 1.2}, "result_summary": {"sharpe_ratio": 0.5}},
    )
    assert r.status_code == 200 and "Ollama" in r.json()["summary_points"][0]


def test_review_accepts_plain_text_from_the_model() -> None:
    from api.alpha_assist import _normalize_review

    assert _normalize_review({"summary_points": ["a"], "risk_points": ["b"]}, "") == {
        "summary_points": ["a"],
        "risk_points": ["b"],
    }
    assert _normalize_review(None, "just text")["summary_points"] == ["just text"]
    assert _normalize_review(None, "")["summary_points"]


def test_sanitize_metrics_blob_smoke() -> None:
    """Regression: depth must be passed as second positional arg to inner trim."""
    s = sanitize_metrics_blob({"total_return_pct": 1.2}, {"nested": {"x": [1, 2, 3]}})
    assert "metrics" in s
    assert "result_summary" in s


def test_price_level_warnings_flag_only_bare_adjusted_levels() -> None:
    def lines(body: str) -> list[str]:
        return [w.split(":")[0] for w in price_level_warnings(f"def alpha(ctx):\n    {body}\n")]

    assert lines("return ctx.cs.rank(ctx.close)") == ["line 2"]
    assert lines("x = 1; return ctx.vwap") == ["line 2"]
    assert lines("return cs.rank(ctx.close / ts.delay(ctx.close, 5))") == []
    assert lines("return cs.rank(ctx.raw_close)") == []
    assert lines("return cs.rank(ctx.volume)") == []
    assert lines("return cs.rank(") == []  # reported as a syntax error elsewhere
