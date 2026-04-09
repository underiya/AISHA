# Voice Assistant

A modular, offline voice assistant built on **whisper-stream** (STT), **Ollama** (LLM), and **Kokoro** (TTS).

---

## Project layout

```
assistant/
├── app/
│   ├── main.py          # Entry point — signal handling, sys.exit
│   ├── bootstrap.py     # Dependency wiring (builds a ready Pipeline)
│   └── pipeline.py      # Orchestration: STT → LLM → TTS loop
│
├── core/                # ⚠️  Read-only — do not edit
│   ├── config.py        # Frozen dataclass settings (MicConfig, AudioConfig, …)
│   ├── logger.py        # get_logger() factory
│   └── state_machine.py # StateMachine + AssistantState enum
│
├── services/
│   ├── stt/
│   │   └── whisper_service.py   # STTService — wraps whisper-stream binary
│   ├── tts/
│   │   ├── base.py              # BaseTTSService (ABC)
│   │   └── kokoro_service.py    # KokoroTTSService (implements BaseTTSService)
│   ├── llm/
│   │   └── llm_service.py       # LLMService — Ollama streaming client
│   └── audio/
│       └── mic_service.py       # MicService — device detection & retry
│
├── domain/
│   └── models.py        # STTResult, PipelineEvent, TTSProvider, AssistantState re-export
│
├── utils/
│   └── helpers.py       # clean_text(), is_artifact()
│
├── tests/               # pytest suite (43 tests, no external deps required)
│
└── requirements.txt
```

---

## Prerequisites

| Tool                        | Purpose              | Install                                                                      |
| --------------------------- | -------------------- | ---------------------------------------------------------------------------- |
| Python 3.11+                | Runtime              | —                                                                            |
| [Ollama](https://ollama.ai) | LLM server           | `curl -fsSL https://ollama.ai/install.sh \| sh`                              |
| whisper-stream              | Real-time STT binary | Build from [ggerganov/whisper.cpp](https://github.com/ggerganov/whisper.cpp) |
| GGML model                  | Whisper weights      | `./models/download-ggml-model.sh base.en`                                    |
| PortAudio                   | Audio I/O            | `sudo apt install portaudio19-dev`                                           |

---

## Installation

```bash
# 1. Clone / unpack the project
cd assistant

# 2. Create a virtual environment
uv venv && source .venv/Scripts/activate

# 3. Install Python dependencies
uv add -r requirements.txt

# 4. Pull the LLM model
ollama pull gemma3:1b


# Download app version https://github.com/ggml-org/whisper.cpp/releases

# paste Release folder in the AISHA folder
# Release/models/<download the whisper models>



# 5. Set paths to whisper binary and model (or export env vars)
export WHISPER_BINARY=.Release/whisper-stream
export WHISPER_MODEL=.Release/models/ggml-base.en.bin
```

---

## Running

```bash
# From the project root
python -m app.main
```

Say **"hey assistant"** to wake the assistant, then speak your command.

---

## Configuration

All settings live in `core/config.py` (frozen dataclasses). Override by
subclassing `Settings` and passing an instance to `build_pipeline()`:

```python
from core.config import Settings, LLMConfig
from app.bootstrap import build_pipeline

cfg = Settings(llm=LLMConfig(model="llama3.2:3b", timeout=60.0))
pipeline = build_pipeline(cfg)
pipeline.run()
```

### Key settings

| Class         | Field            | Default     | Description                        |
| ------------- | ---------------- | ----------- | ---------------------------------- |
| `MicConfig`   | `retry_interval` | `2.0`       | Seconds between mic-search retries |
| `MicConfig`   | `max_retries`    | `None`      | `None` = retry forever             |
| `AudioConfig` | `sample_rate`    | `16000`     | Whisper sample rate (Hz)           |
| `AudioConfig` | `record_seconds` | `5`         | Max chunk length fed to Whisper    |
| `LLMConfig`   | `model`          | `gemma3:1b` | Ollama model tag                   |
| `LLMConfig`   | `timeout`        | `30.0`      | Generation timeout (s)             |
| `TTSConfig`   | `provider`       | `kokoro`    | TTS backend identifier             |

---

## Adding a new TTS backend

1. Create `services/tts/my_backend.py` and subclass `BaseTTSService`:

```python
from services.tts.base import BaseTTSService

class MyTTSService(BaseTTSService):
    def push_text(self, text: str) -> None: ...
    def flush(self) -> None: ...
    def stop(self) -> None: ...
```

2. Swap it in `app/bootstrap.py` — nothing else needs to change.

---

## Tests

```bash
# All 43 tests, no external services needed
pytest tests/ -v
```

Tests use `unittest.mock` throughout — Ollama, Kokoro, PyAudio, and the
whisper binary are never called during the test suite.

---

## State machine

```
         wake word
SLEEPING ──────────► LISTENING
    ▲                    │  ▲
    │ idle timeout        │  │ finish_processing
    │                    ▼  │
    └──────────────── PROCESSING
```

All transitions are validated — invalid ones are logged and rejected silently.

---

## Signals

| Signal              | Effect                        |
| ------------------- | ----------------------------- |
| `Ctrl-C` / `SIGINT` | Graceful shutdown             |
| `SIGTERM`           | Graceful shutdown (Unix only) |
