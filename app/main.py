"""Main entry point for the voice assistant."""

import signal
import sys

from core.logger import get_logger
from app.bootstrap import build_pipeline


def main() -> None:
    logger = get_logger("Main")
    logger.info("🚀 Voice Assistant starting…")

    try:
        pipeline = build_pipeline()
    except RuntimeError as e:
        logger.error(f"❌ Startup failed: {e}")
        sys.exit(1)

    # Graceful shutdown on Ctrl-C / SIGTERM
    def _shutdown(signum, frame):
        logger.info("Signal received — shutting down…")
        pipeline.shutdown()

    signal.signal(signal.SIGINT, _shutdown)
    if hasattr(signal, 'SIGTERM'):
        signal.signal(signal.SIGTERM, _shutdown)

    exit_code = pipeline.run()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()