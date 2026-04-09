"""Microphone availability and device selection service."""

import time
from typing import Optional

from core.logger import get_logger
from core.config import MicConfig

try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False


class MicService:
    """Detects and waits for a usable microphone input device."""

    def __init__(self, config: Optional[MicConfig] = None):
        self.config = config or MicConfig()
        self.logger = get_logger("Mic")

    def find_device(self) -> Optional[int]:
        """Return the index of a suitable input device, or None.

        Prefers physical mics over virtual/loopback devices.
        """
        if not PYAUDIO_AVAILABLE:
            self.logger.warning("pyaudio not installed — using system default device (-1)")
            return -1

        pa = pyaudio.PyAudio()
        try:
            best: Optional[int] = None
            for i in range(pa.get_device_count()):
                info = pa.get_device_info_by_index(i)
                if info.get("maxInputChannels", 0) < 1:
                    continue
                name: str = info.get("name", "")
                # Skip virtual / loopback devices
                if any(v.lower() in name.lower() for v in self.config.virtual_devices):
                    self.logger.debug(f"Skipping virtual device: {name}")
                    continue
                self.logger.debug(f"Found input device [{i}]: {name}")
                best = i
                break   # take the first real mic
            return best
        finally:
            pa.terminate()

    def wait_for_mic(self) -> Optional[int]:
        """Block until a microphone is available (or max retries exhausted).

        Returns:
            Device index, or None if none found within the retry budget
        """
        attempt = 0
        while True:
            device = self.find_device()
            if device is not None:
                self.logger.info(f"Microphone ready (device index {device})")
                return device

            attempt += 1
            if self.config.max_retries is not None and attempt >= self.config.max_retries:
                self.logger.error("No microphone found after max retries")
                return None

            self.logger.warning(
                f"No microphone found (attempt {attempt}). "
                f"Retrying in {self.config.retry_interval}s…"
            )
            time.sleep(self.config.retry_interval)