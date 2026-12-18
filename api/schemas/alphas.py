"""Alpha CRUD, lint and assist request/response models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

from shunya.algorithm.finstrat import FinStratParams


_SOURCE_MAX = 524_288  # 512 KiB, aligned with shunya.algorithm.inline_alpha


def _require_source(v: object) -> object:
    if isinstance(v, str) and not v.strip():
        raise ValueError("source_code must not be blank")
    return v


class AlphaCreate(BaseModel):
    """POST body to persist a new alpha (``source_code`` defines ``alpha(ctx)``)."""
    name: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")
    description: Optional[str] = Field(default=None, max_length=2048)
    source_code: str = Field(max_length=_SOURCE_MAX)
    finstrat_config: FinStratParams = FinStratParams()
    default_universe_id: Optional[str] = Field(default=None, max_length=64)

    _source = field_validator("source_code", mode="before")(_require_source)

    @field_validator("default_universe_id", mode="before")
    @classmethod
    def _blank_universe_id(cls, v: object) -> object:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return v


class AlphaPatch(BaseModel):
    """PATCH body with optional fields for an existing alpha."""
    name: Optional[str] = Field(default=None, min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")
    description: Optional[str] = Field(default=None, max_length=2048)
    source_code: Optional[str] = Field(default=None, max_length=_SOURCE_MAX)
    finstrat_config: Optional[FinStratParams] = None
    default_universe_id: Optional[str] = Field(default=None, max_length=64)

    _source = field_validator("source_code", mode="before")(_require_source)

    @field_validator("default_universe_id", mode="before")
    @classmethod
    def _blank_universe_id_patch(cls, v: object) -> object:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return v


class AlphaOut(BaseModel):
    """Stored alpha definition returned by alpha CRUD routes."""
    id: str
    name: str
    description: Optional[str]
    source_code: str
    finstrat_config: dict[str, Any]
    default_universe_id: Optional[str] = None
    created_at: datetime
    updated_at: datetime


# --- User-defined universes -------------------------------------------------


class AlphaLintBodyRequest(BaseModel):
    """POST body with alpha source to lint via pyright."""
    source_body: str = Field(..., max_length=_SOURCE_MAX)

    @field_validator("source_body", mode="before")
    @classmethod
    def _strip_body(cls, v: object) -> object:
        if isinstance(v, str):
            return v
        return v


class AlphaLintDiagnostic(BaseModel):
    """One pyright diagnostic on wrapped alpha source."""
    severity: str
    message: str
    startLineNumber: int
    startColumn: int
    endLineNumber: int
    endColumn: int


class AlphaLintBodyResponse(BaseModel):
    """Lint diagnostics for an alpha function body."""
    diagnostics: list[AlphaLintDiagnostic]


class AlphaAssistBodyRequest(BaseModel):
    """POST body for LLM assist on alpha source."""
    source_body: str = Field(..., max_length=_SOURCE_MAX)
    alpha_name: Optional[str] = Field(default=None, max_length=128)
    alpha_description: Optional[str] = Field(default=None, max_length=2048)


class AlphaAssistMarker(BaseModel):
    """Editor marker mirroring an assist issue range."""
    severity: str
    message: str
    startLineNumber: int
    startColumn: int
    endLineNumber: int
    endColumn: int


class AlphaAssistIssue(BaseModel):
    """Assist suggestion with optional corrected_body."""
    id: str
    severity: str
    message: str
    startLineNumber: int
    startColumn: int
    endLineNumber: int
    endColumn: int
    corrected_body: Optional[str] = None


class AlphaAssistBodyResponse(BaseModel):
    """``markers`` mirrors issue coordinates for older clients; prefer ``issues``."""

    issues: list[AlphaAssistIssue] = Field(default_factory=list)
    markers: list[AlphaAssistMarker] = Field(default_factory=list)


class AlphaAssistBacktestReviewRequest(BaseModel):
    """POST body to review backtest metrics against alpha source."""
    source_body: str = Field(..., max_length=_SOURCE_MAX)
    alpha_name: Optional[str] = Field(default=None, max_length=128)
    alpha_description: Optional[str] = Field(default=None, max_length=2048)
    metrics: dict[str, Any] = Field(default_factory=dict)
    result_summary: Optional[dict[str, Any]] = None

    @field_validator("source_body", mode="before")
    @classmethod
    def _strip_body(cls, v: object) -> object:
        return v if isinstance(v, str) else v


class AlphaAssistBacktestReviewResponse(BaseModel):
    """Structured bullets for UI; ``summary_markdown`` is kept for older clients."""

    summary_points: list[str] = Field(default_factory=list)
    risk_points: list[str] = Field(default_factory=list)
    summary_markdown: str = ""
    suggested_body: Optional[str] = None

# --- Alpaca account (equity-focused) --------------------------------

# --- Manual OMS order entry / blotter -----------------------------------------------
