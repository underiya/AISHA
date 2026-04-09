from dataclasses import dataclass, field
from typing import List, Optional
import os


@dataclass(frozen=True)
class MicConfig:
    retry_interval: float = 2.0
    max_retries: Optional[int] = None
    virtual_devices: List[str] = field(default_factory=lambda: [
        "Stereo Mix", "Virtual", "Cable Output"
    ])


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    record_seconds: int = 5


@dataclass(frozen=True)
class LLMConfig:
    model: str = "gemma3:1b"
    timeout: float = 30.0


@dataclass(frozen=True)
class TTSConfig:
    provider: str = "kokoro"
    repo_id: str = "hexgrad/Kokoro-82M"


@dataclass(frozen=True)
class Settings:
    mic: MicConfig = MicConfig()
    audio: AudioConfig = AudioConfig()
    llm: LLMConfig = LLMConfig()
    tts: TTSConfig = TTSConfig()
    debug: bool = True


settings = Settings()