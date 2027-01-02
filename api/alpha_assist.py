"""AI review of a finished backtest through Ollama (``SHUNYA_API_OLLAMA_*``; off when no host is set)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from api.alpha_assist_context import build_shared_user_context
from api.settings import get_settings
from api.tunable_config import get_effective_tunables

_log = logging.getLogger(__name__)

_METRICS_JSON_MAX = 48_000

_BACKTEST_SYSTEM = """You interpret **backtest numeric metrics** (JSON in the user message) plus the algorithm source.
Respond with ONLY JSON (no markdown fences, no prose before or after):
{
  "summary_points": string[],
  "risk_points": string[]
}

Rules:
- Each bullet in summary_points and risk_points must tie to a **specific metric name or number** from the provided JSON (say which metric).
- Use 3–8 summary_points and 3–8 risk_points when data supports them; fewer is OK if sparse.
- risk_points: robustness / limitations suggested **by the numbers** (drawdown, turnover, Sharpe, etc.), not generic DSL advice.
- Do **not** repeat generic warnings about fun/jnp/cs/ts."""


def _ollama_chat(host: str, model: str, system: str, user: str, timeout: float) -> str:
    url = f"{host.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
    }
    with httpx.Client(timeout=httpx.Timeout(timeout)) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    if isinstance(data, dict):
        msg = data.get("message")
        if isinstance(msg, dict):
            return str(msg.get("content", ""))
        if isinstance(msg, str):
            return msg
    return str(data)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    t = text.strip()
    if "```" in t:
        for block in t.split("```"):
            b = block.strip()
            if b.lower().startswith("json"):
                b = b[4:].lstrip()
            if b.startswith("{"):
                t = b
                break
    m = re.search(r"\{[\s\S]*\}\s*$", t)
    if m:
        t = m.group(0)
    try:
        val = json.loads(t)
    except json.JSONDecodeError:
        return None
    return val if isinstance(val, dict) else None


def sanitize_metrics_blob(metrics: dict[str, Any], summary: dict[str, Any] | None) -> str:
    """Flatten metrics + summary to a size-capped JSON string (numbers / small structures only)."""
    blob: dict[str, Any] = {"metrics": metrics, "result_summary": summary or {}}

    def _trim(o: Any, depth: int) -> Any:
        if depth <= 0:
            return "…"
        if isinstance(o, dict):
            return {str(k)[:64]: _trim(v, depth - 1) for k, v in list(o.items())[:80]}
        if isinstance(o, (list, tuple)):
            return [_trim(v, depth - 1) for v in o[:30]]
        if isinstance(o, (int, float, bool)) or o is None:
            return o
        if isinstance(o, str):
            s = o.strip()
            return s[:400] + ("…" if len(s) > 400 else "")
        return str(o)[:200]

    trimmed = _trim(blob, 5)
    s = json.dumps(trimmed, default=str, indent=2)
    if len(s.encode("utf-8")) > _METRICS_JSON_MAX:
        s = s.encode("utf-8")[:_METRICS_JSON_MAX].decode("utf-8", errors="ignore") + "\n…truncated"
    return s


def _extract_md_bullets(text: str) -> list[str]:
    out: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        s = line.strip()
        if s.startswith("- ") or s.startswith("* "):
            b = s[2:].strip()
        else:
            continue
        if b:
            out.append(b[:2000])
    return out


def _split_markdown_summary_risks(md: str) -> tuple[list[str], list[str]]:
    t = md.replace("\r\n", "\n").strip()
    if not t:
        return [], []
    m = re.search(r"\n#{1,3}\s*risks\b[^\n]*\n", t, flags=re.IGNORECASE)
    if m:
        head = t[: m.start()].strip()
        tail = t[m.end() :].strip()
        return _extract_md_bullets(head), _extract_md_bullets(tail)
    return _extract_md_bullets(t), []


def _normalize_string_list(val: Any, cap: int = 24) -> list[str]:
    if not isinstance(val, list):
        return []
    out: list[str] = []
    for x in val:
        if isinstance(x, (str, int, float, bool)) or x is None:
            s = str(x).strip()
            if s and s not in out:
                out.append(s[:2000])
        if len(out) >= cap:
            break
    return out


def _normalize_review(obj: dict[str, Any] | None, raw_text: str) -> dict[str, Any]:
    d = obj or {}
    sp = _normalize_string_list(d.get("summary_points"))
    rp = _normalize_string_list(d.get("risk_points"))
    markdown = d.get("summary_markdown")
    text = (markdown if isinstance(markdown, str) else raw_text).strip()
    if not sp and not rp and text:
        sp, rp = _split_markdown_summary_risks(text)
        if not sp and not rp:
            sp = [text[:4000]]
    return {"summary_points": sp or ([] if rp else ["The model returned an empty review."]), "risk_points": rp}


def run_alpha_backtest_review(
    *,
    source_code: str,
    alpha_name: str | None,
    alpha_description: str | None,
    metrics: dict[str, Any],
    result_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return ``summary_points`` and ``risk_points``; failures are reported as a summary point."""
    tun = get_effective_tunables()
    host = (get_settings().ollama_host or "").strip().rstrip("/")
    if not host:
        return {"summary_points": ["Ollama is not configured (`SHUNYA_API_OLLAMA_HOST`)."], "risk_points": []}
    metrics_block = sanitize_metrics_blob(metrics, result_summary)
    user = build_shared_user_context(
        alpha_name=alpha_name,
        alpha_description=alpha_description,
        source_code=source_code,
        extra_sections={"Backtest numbers (sanitized JSON)": "```json\n" + metrics_block + "\n```"},
    )
    try:
        content = _ollama_chat(
            host, (tun.ollama_model or "llama3.2").strip(), _BACKTEST_SYSTEM, user, float(tun.ollama_timeout_seconds)
        )
    except (httpx.HTTPError, OSError, ValueError, TypeError) as exc:
        _log.warning("ollama backtest review failed: %s", exc)
        return {"summary_points": [f"Review failed: {exc}"], "risk_points": []}
    return _normalize_review(_extract_json_object(content), str(content)[:8000])
