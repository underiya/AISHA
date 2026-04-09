"""Bootstrap — wires all dependencies and returns a ready Pipeline."""

from core.config import Settings, settings as default_settings
from core.state_machine import StateMachine
from services.audio.mic_service import MicService
from services.stt.whisper_service import STTService
from services.llm.llm_service import LLMService
from services.tts.kokoro_service import KokoroTTSService
from app.pipeline import Pipeline
from core.logger import get_logger

# Default whisper binary / model paths — override via env or Settings
import os
WHISPER_BINARY = os.environ.get("WHISPER_BINARY", "./Release/whisper-stream.exe")
WHISPER_MODEL  = os.environ.get("WHISPER_MODEL",  "./Release/models/ggml-base-q5_1.bin")


def build_pipeline(cfg: Settings = default_settings) -> Pipeline:
    """Instantiate every service and return a wired Pipeline.

    Args:
        cfg: Application settings

    Returns:
        Ready-to-run Pipeline instance

    Raises:
        RuntimeError: If a required component cannot be initialised
    """
    logger = get_logger("Bootstrap")

    # --- Microphone ---
    logger.info("🔍 Detecting microphone…")
    mic_service = MicService(cfg.mic)
    device_index = mic_service.wait_for_mic()
    if device_index is None:
        raise RuntimeError("No microphone available — cannot start")

    # --- STT ---
    logger.info("🎙️  Initialising STT…")
    stt = STTService(
        whisper_binary=WHISPER_BINARY,
        whisper_model=WHISPER_MODEL,
        capture_device_id=device_index if device_index >= 0 else -1,
        audio_config=cfg.audio,
    )

    # --- LLM ---
    logger.info("🧠 Initialising LLM…")
    llm = LLMService(config=cfg.llm)

    # --- TTS ---
    logger.info("🔊 Initialising TTS…")
    tts = KokoroTTSService(
        lang_code='a',
        voice='af_heart',
        rate=1.0,
        volume=1.0,
    )

    # --- State machine ---
    state_machine = StateMachine(idle_timeout=15.0)

    logger.info("✅ All components ready")

    return Pipeline(
        settings=cfg,
        stt=stt,
        llm=llm,
        tts=tts,
        state_machine=state_machine,
    )