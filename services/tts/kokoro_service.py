"""Text-to-speech service using Kokoro TTS (neural network-based, high quality)."""

import threading
import queue
import numpy as np
import wave
from typing import Optional
import pyaudio

from services.tts.base import BaseTTSService

try:
    from kokoro import KPipeline
    KOKORO_AVAILABLE = True
except ImportError:
    KOKORO_AVAILABLE = False


class KokoroTTSService(BaseTTSService):
    """Advanced TTS using Kokoro — neural network-based, high quality."""

    def __init__(
        self,
        lang_code: str = 'a',
        voice: str = 'af_heart',
        rate: float = 1.0,
        volume: float = 1.0,
    ):
        """Initialize Kokoro TTS.

        Args:
            lang_code: Language code ('a'=American English, 'b'=British English…)
            voice: Voice identifier (e.g. 'af_heart', 'af_bella')
            rate: Speech rate modifier (1.0 = normal)
            volume: Volume level (0.0 – 1.0)
        """
        if not KOKORO_AVAILABLE:
            raise ImportError(
                "Kokoro TTS not available. Install with: pip install kokoro"
            )

        self.lang_code = lang_code
        self.voice = voice
        self.rate = rate
        self.volume = volume

        self.pipeline = KPipeline(lang_code=lang_code)

        self.pyaudio_instance = pyaudio.PyAudio()
        self.sample_rate = 24000   # Kokoro's native sample rate
        self.channels = 1          # Mono

        self._stop_event = threading.Event()
        self._text_queue: queue.Queue[Optional[str]] = queue.Queue()
        self._audio_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue()
        self.text_buffer = ""

        self._tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self._playback_thread = threading.Thread(target=self._playback_worker, daemon=True)
        self._tts_thread.start()
        self._playback_thread.start()

    # ------------------------------------------------------------------
    # Internal workers
    # ------------------------------------------------------------------

    def _tts_worker(self) -> None:
        """Convert queued text to audio chunks."""
        while not self._stop_event.is_set():
            try:
                text = self._text_queue.get(timeout=0.1)
                if text is None:
                    break

                for result in self.pipeline(text, voice=self.voice, speed=self.rate):
                    if result.audio is not None and not self._stop_event.is_set():
                        audio_data = result.audio.numpy() * self.volume
                        self._audio_queue.put(audio_data)

            except queue.Empty:
                continue
            except Exception as e:
                print(f"[KokoroTTS Worker] {e}")

    def _playback_worker(self) -> None:
        """Play audio chunks from the audio queue."""
        stream = None
        try:
            stream = self.pyaudio_instance.open(
                format=pyaudio.paInt16,
                channels=self.channels,
                rate=self.sample_rate,
                output=True,
            )
            while not self._stop_event.is_set():
                try:
                    audio_data = self._audio_queue.get(timeout=0.1)
                    if audio_data is None:
                        break
                    audio_int16 = (audio_data * 32767).astype(np.int16)
                    if not self._stop_event.is_set():
                        stream.write(audio_int16.tobytes())
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"[KokoroTTS Playback] {e}")
        finally:
            if stream:
                stream.close()

    # ------------------------------------------------------------------
    # BaseTTSService interface
    # ------------------------------------------------------------------

    def push_text(self, text: str) -> None:
        """Queue text for streaming TTS.

        Buffers until a sentence boundary or 100-char threshold is hit.
        """
        text = self._sanitize(text)
        if not text:
            return
        self.text_buffer += text
        if any(c in self.text_buffer for c in '.!?;\n') or len(self.text_buffer) > 100:
            self._text_queue.put(self.text_buffer)
            self.text_buffer = ""

    def flush(self) -> None:
        """Force-speak any remaining buffered text."""
        if self.text_buffer.strip():
            self._text_queue.put(self.text_buffer.strip())
            self.text_buffer = ""

    def stop(self) -> None:
        """Interrupt playback and drain all queues."""
        self._stop_event.set()
        self._drain(self._text_queue)
        self._drain(self._audio_queue)
        self.text_buffer = ""
        self._stop_event.clear()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitize(text: str) -> str:
        return ''.join(c for c in text if c.isprintable() or c.isspace()).strip()

    @staticmethod
    def _drain(q: queue.Queue) -> None:
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def save_to_file(self, text: str, filename: str) -> None:
        """Save generated speech to a WAV file."""
        try:
            with wave.open(filename, 'wb') as wav:
                wav.setnchannels(self.channels)
                wav.setsampwidth(2)
                wav.setframerate(self.sample_rate)
                for result in self.pipeline(text, voice=self.voice, speed=self.rate):
                    if result.audio is not None:
                        audio_int16 = (result.audio.numpy() * self.volume * 32767).astype(np.int16)
                        wav.writeframes(audio_int16.tobytes())
        except Exception as e:
            print(f"[KokoroTTS Save] {e}")

    def __del__(self) -> None:
        self.stop()
        try:
            self.pyaudio_instance.terminate()
        except Exception:
            pass