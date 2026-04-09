"""Shared domain models, enums, and data types used across the application."""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

# Re-export from the canonical source so callers only need one import path
from core.state_machine import AssistantState  # noqa: F401


# ---------------------------------------------------------------------------
# STT
# ---------------------------------------------------------------------------

@dataclass
class STTResult:
    """Result from speech recognition."""
    text: str
    is_final: bool = True
    duration: float = 0.0


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------

class TTSProvider(str, Enum):
    KOKORO = "kokoro"


# ---------------------------------------------------------------------------
# Pipeline events
# ---------------------------------------------------------------------------

@dataclass
class PipelineEvent:
    """Generic event passed through the pipeline."""
    kind: str          # "wake_word" | "command" | "llm_token" | "error"
    payload: str = ""
    meta: Optional[dict] = None