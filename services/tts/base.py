"""Abstract base class for TTS providers."""

from abc import ABC, abstractmethod


class BaseTTSService(ABC):
    """Contract that every TTS backend must satisfy."""

    @abstractmethod
    def push_text(self, text: str) -> None:
        """Queue text for speaking (streaming-friendly)."""

    @abstractmethod
    def flush(self) -> None:
        """Speak any buffered text immediately."""

    @abstractmethod
    def stop(self) -> None:
        """Interrupt playback and clear all queues."""