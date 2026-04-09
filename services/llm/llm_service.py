"""Large Language Model integration via Ollama."""

import threading
from typing import Optional, Callable, Iterator

try:
    import ollama
except ImportError:
    ollama = None

from core.logger import get_logger
from core.config import LLMConfig


class LLMService:
    """Ollama LLM client with streaming and interruption support."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ):
        """Initialize LLM client.

        Args:
            config: LLM configuration (uses defaults if None)
            on_token: Optional callback invoked for every streamed token
        """
        self.config = config or LLMConfig()
        self.on_token = on_token
        self.logger = get_logger("LLM")

        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        if ollama is None:
            self.logger.error("Ollama not installed. Run: pip install ollama")
            raise ImportError("ollama package required")

    # ------------------------------------------------------------------
    # Core generation
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> Iterator[str]:
        """Stream response tokens.

        Args:
            prompt: User message
            system_prompt: Overrides config system prompt when supplied

        Yields:
            Individual response tokens
        """
        if not self._check_model():
            yield f"[Error: Model '{self.config.model}' not available]"
            return

        sys_prompt = system_prompt or getattr(self.config, 'system_prompt', "You are a helpful assistant.")

        with self._lock:
            self._stop_event.clear()

        try:
            stream = ollama.chat(
                model=self.config.model,
                messages=[
                    {'role': 'system', 'content': sys_prompt},
                    {'role': 'user', 'content': prompt},
                ],
                stream=True,
            )

            for chunk in stream:
                if self._stop_event.is_set():
                    self.logger.info("Generation interrupted")
                    break

                if chunk.get("done"):
                    break

                content = chunk.get("message", {}).get("content", "")
                if content:
                    yield content
                    if self.on_token:
                        try:
                            self.on_token(content)
                        except Exception as e:
                            self.logger.error(f"Token callback error: {e}")

        except Exception as e:
            self.logger.error(f"Generation error: {e}")
            yield f"\n[Error: {e}]"

    def ask(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Non-streaming helper — returns the full response string."""
        return "".join(self.generate(prompt, system_prompt))

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def stop(self) -> None:
        """Signal the current generation to stop."""
        self._stop_event.set()

    def is_generating(self) -> bool:
        """True if not interrupted."""
        return not self._stop_event.is_set()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _check_model(self) -> bool:
        try:
            ollama.show(self.config.model)
            return True
        except Exception:
            self.logger.error(
                f"Model '{self.config.model}' not found. "
                f"Run: ollama pull {self.config.model}"
            )
            return False

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop()