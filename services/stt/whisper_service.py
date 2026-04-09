"""Speech-to-text service using whisper-stream."""

import os
import queue
import re
import subprocess
import threading
import time
from typing import Callable, Optional

from core.logger import get_logger
from core.config import AudioConfig
from domain.models import STTResult
from utils.helpers import ANSI_ESCAPE


class STTService:
    """Speech-to-text engine wrapping the whisper-stream binary."""

    def __init__(
        self,
        whisper_binary: str,
        whisper_model: str,
        capture_device_id: int = -1,
        audio_config: Optional[AudioConfig] = None,
        on_text: Optional[Callable[[str], None]] = None,
    ):
        """Initialize STT.

        Args:
            whisper_binary: Path to the whisper-stream executable
            whisper_model: Path to the GGML model file
            capture_device_id: Audio device index (-1 = system default)
            audio_config: AudioConfig instance (uses defaults if None)
            on_text: Optional callback invoked for every incremental text chunk
        """
        self.whisper_binary = whisper_binary
        self.whisper_model = whisper_model
        self.capture_device_id = capture_device_id
        self.config = audio_config or AudioConfig()
        self.on_text = on_text
        self.logger = get_logger("STT")

        self._queue: queue.Queue[str] = queue.Queue()
        self._process: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._running = False
        self._lock = threading.Lock()
        self._last_full_text = ""

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> bool:
        """Start the whisper-stream subprocess and reader thread."""
        with self._lock:
            if self._running:
                self.logger.warning("STT already running")
                return True

            if not self._validate_files():
                return False

            self._stop_event.clear()
            self._pause_event.clear()
            self._last_full_text = ""

            try:
                self._process = subprocess.Popen(
                    self._build_command(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
                self._thread = threading.Thread(
                    target=self._process_stream, daemon=True
                )
                self._thread.start()
                self._running = True
                self.logger.info("STT started")
                return True
            except Exception as e:
                self.logger.error(f"Failed to start STT: {e}")
                return False

    def stop(self, timeout: float = 3.0) -> bool:
        """Gracefully stop the STT engine."""
        with self._lock:
            if not self._running:
                return True
            self._stop_event.set()
            self._running = False

        if self._process and self._process.poll() is None:
            try:
                self._process.terminate()
                self._process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.logger.warning("Process didn't terminate, killing…")
                try:
                    self._process.kill()
                    self._process.wait()
                except Exception as e:
                    self.logger.error(f"Kill error: {e}")
            except Exception as e:
                self.logger.error(f"Stop error: {e}")

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

        self._drain_queue()
        self._last_full_text = ""
        self.logger.info("STT stopped")
        return True

    # ------------------------------------------------------------------
    # Pause / resume (used during LLM generation)
    # ------------------------------------------------------------------

    def pause(self) -> None:
        """Pause processing; discards audio received while paused."""
        self._pause_event.set()
        self.logger.debug("STT paused")

    def resume(self) -> None:
        """Resume processing and clear stale context."""
        self._pause_event.clear()
        self._last_full_text = ""
        self._drain_queue()
        self.logger.debug("STT resumed")

    # ------------------------------------------------------------------
    # Text retrieval
    # ------------------------------------------------------------------

    def get_text(
        self,
        timeout: float = 1.0,
        max_duration: Optional[float] = None,
    ) -> str:
        """Collect chunks until silence is detected.

        Args:
            timeout: Silence duration (seconds) that signals end-of-utterance
            max_duration: Hard cap on listening time

        Returns:
            Transcribed utterance, or "" if nothing usable was heard
        """
        max_dur = max_duration or self.config.record_seconds * 4
        min_len = 4   # Minimum chars for a valid utterance
        buffer = ""
        last_time = time.time()
        start_time = time.time()

        while True:
            if time.time() - start_time > max_dur:
                result = buffer.strip()
                if result:
                    self._last_full_text = ""
                return result if len(result) >= min_len else ""

            if self._stop_event.is_set():
                return ""

            if self._pause_event.is_set():
                time.sleep(0.1)
                continue

            try:
                text = self._queue.get(timeout=0.1)
                if text:
                    buffer += text
                    last_time = time.time()
            except queue.Empty:
                if buffer and (time.time() - last_time > timeout):
                    result = buffer.strip()
                    if len(result) >= min_len:
                        self._last_full_text = ""
                        return result
                    return ""
                if not buffer:
                    return ""

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _validate_files(self) -> bool:
        if not os.path.isfile(self.whisper_binary):
            self.logger.error(f"Binary not found: {self.whisper_binary}")
            return False
        if not os.path.isfile(self.whisper_model):
            self.logger.error(f"Model not found: {self.whisper_model}")
            return False
        return True

    def _build_command(self) -> list[str]:
        cmd = [
            self.whisper_binary,
            "-m", self.whisper_model,
            "--step", str(self.config.sample_rate // 10),   # 100 ms chunks
            "--length", str(self.config.record_seconds * 1000),
            "--language", "en",
        ]
        if self.capture_device_id >= 0:
            cmd.extend(["-c", str(self.capture_device_id)])
        return cmd

    def _clean_line(self, line: str) -> str:
        line = line.replace('\r\n', '\n').replace('\r', '')
        line = ANSI_ESCAPE.sub('', line)
        line = ''.join(c for c in line if c.isprintable() or c in '\n\t')
        return line.strip()

    def _process_stream(self) -> None:
        self.logger.info("Audio stream reader started")
        try:
            for raw_line in self._process.stdout:
                if self._stop_event.is_set():
                    break
                if self._pause_event.is_set():
                    continue

                line = self._clean_line(raw_line)
                if not line or "[BLANK_AUDIO]" in line.upper() or len(line) < 2:
                    continue

                # Compute delta (only new text beyond what was already seen)
                if line.startswith(self._last_full_text) and self._last_full_text:
                    delta = line[len(self._last_full_text):].strip()
                else:
                    delta = line

                if delta and len(delta) >= 2:
                    if self._pause_event.is_set():
                        continue
                    self._queue.put(delta)
                    self._last_full_text = line
                    if self.on_text and not self._pause_event.is_set():
                        try:
                            self.on_text(delta)
                        except Exception as e:
                            self.logger.error(f"on_text callback error: {e}")
                elif delta:
                    self._last_full_text = line

        except Exception as e:
            self.logger.error(f"Stream error: {e}")
        finally:
            self.logger.info("Audio stream reader stopped")

    def _drain_queue(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()