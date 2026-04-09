"""Pipeline — orchestrates STT → LLM → TTS in a clean loop."""

import threading
import time
from typing import Optional

from core.logger import get_logger
from core.state_machine import StateMachine, AssistantState
from core.config import Settings
from services.stt.whisper_service import STTService
from services.llm.llm_service import LLMService
from services.tts.base import BaseTTSService
from utils.helpers import is_artifact, clean_text


class Pipeline:
    """Connects all services and drives the main assistant loop."""

    WAKE_WORD = "jarvis"   # override via settings if needed

    def __init__(
        self,
        settings: Settings,
        stt: STTService,
        llm: LLMService,
        tts: BaseTTSService,
        state_machine: StateMachine,
    ):
        self.settings = settings
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.sm = state_machine
        self.logger = get_logger("Pipeline")

        self._running = False
        self._shutdown_event = threading.Event()
        self._inference_thread: Optional[threading.Thread] = None

        self._register_state_callbacks()

    # ------------------------------------------------------------------
    # State callbacks
    # ------------------------------------------------------------------

    def _register_state_callbacks(self) -> None:
        self.sm.on_state_change(
            AssistantState.SLEEPING,
            lambda old, new: self.logger.info("💤 Sleeping…"),
        )
        self.sm.on_state_change(
            AssistantState.LISTENING,
            lambda old, new: self._on_listening(),
        )
        self.sm.on_state_change(
            AssistantState.PROCESSING,
            lambda old, new: self._on_processing(),
        )

    def _on_listening(self) -> None:
        self.logger.info("👂 Listening…")
        self.stt.resume()
        self._stop_tts()

    def _on_processing(self) -> None:
        self.logger.debug("⚙️  Processing…")
        self.stt.pause()

    # ------------------------------------------------------------------
    # Wake-word check
    # ------------------------------------------------------------------

    def _is_wake_word(self, text: str) -> bool:
        return self.WAKE_WORD.lower() in text.lower()

    # ------------------------------------------------------------------
    # LLM inference (runs in background thread)
    # ------------------------------------------------------------------

    def _run_inference(self, prompt: str) -> None:
        self._stop_inference()
        self._stop_tts()

        def _worker():
            try:
                print("🤖 Assistant: ", end="", flush=True)
                tts_buffer = ""

                for token in self.llm.generate(prompt):
                    print(token, end="", flush=True)
                    tts_buffer += token

                    # Flush to TTS on sentence boundaries or buffer size
                    if token.endswith(('.', '!', '?', '\n', ';')) or len(tts_buffer) >= 80:
                        self.tts.push_text(tts_buffer)
                        tts_buffer = ""

                if tts_buffer.strip():
                    self.tts.push_text(tts_buffer)
                    self.tts.flush()

                print()
                self.sm.finish_processing()
            except Exception as e:
                self.logger.error(f"Inference error: {e}")
                print()
                self.sm.finish_processing()
            finally:
                self._inference_thread = None

        self._inference_thread = threading.Thread(target=_worker, daemon=True)
        self._inference_thread.start()

    def _stop_inference(self) -> None:
        if self.llm:
            self.llm.stop()
        self._inference_thread = None

    def _stop_tts(self) -> None:
        if self.tts:
            self.tts.stop()

    # ------------------------------------------------------------------
    # Command processing
    # ------------------------------------------------------------------

    def _process_command(self, text: str) -> None:
        text = clean_text(text)
        if not text:
            return
        self.logger.info(f"🧠 You: {text}")
        self.sm.update_activity()

        if self.sm.start_processing():
            self._run_inference(text)
        else:
            self.logger.warning("⏳ Still thinking…")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> int:
        """Start and block until shutdown. Returns exit code."""
        if not self.stt.start():
            self.logger.error("❌ STT failed to start")
            return 1

        self._running = True
        self.logger.info(f"🎙️ Say '{self.WAKE_WORD}' to wake me up.")

        try:
            while self._running and not self._shutdown_event.is_set():
                # Idle-timeout check
                self.sm.check_idle_timeout()

                current = self.sm.state

                if current == AssistantState.PROCESSING:
                    time.sleep(0.5)
                    continue

                # Dynamic STT timeout based on state
                if current == AssistantState.SLEEPING:
                    timeout = 0.5
                else:
                    timeout = 1.0

                try:
                    text = self.stt.get_text(timeout=timeout)
                except Exception as e:
                    self.logger.error(f"STT error: {e}")
                    continue

                if is_artifact(text):
                    continue

                text = clean_text(text)

                if current == AssistantState.SLEEPING:
                    if self._is_wake_word(text):
                        self.sm.wake_up()

                elif current == AssistantState.LISTENING:
                    self._process_command(text)

        except Exception as e:
            self.logger.error(f"Pipeline error: {e}")
            import traceback; traceback.print_exc()
            return 1
        finally:
            self.shutdown()

        return 0

    def shutdown(self) -> None:
        """Stop all services gracefully."""
        self.logger.info("🛑 Shutting down pipeline…")
        self._shutdown_event.set()
        self._running = False
        self.stt.stop()
        self.llm.stop()
        self.tts.stop()