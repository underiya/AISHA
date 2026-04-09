"""Utility helpers shared across services."""

import re

# ANSI escape sequence pattern
ANSI_ESCAPE = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')


def clean_text(text: str) -> str:
    """Remove ANSI codes and normalize whitespace."""
    text = ANSI_ESCAPE.sub('', text)
    text = ' '.join(text.split())
    return text.strip()


def is_artifact(text: str, min_length: int = 4) -> bool:
    """Return True if the text looks like an STT artifact / noise.

    Args:
        text: Raw transcribed text
        min_length: Minimum character count to be considered real speech
    """
    if not text:
        return True

    cleaned = clean_text(text)
    if not cleaned or len(cleaned) < min_length:
        return True

    artifacts = ['[start speaking]', '[speak now]', '...', '[noise]', '[2k']
    if any(a in cleaned.lower() for a in artifacts):
        return True

    # Repeated-word echo  ("Hello. Hello. Hello.")
    words = cleaned.replace('.', '').split()
    if len(words) >= 3 and len(set(words)) == 1:
        return True

    return False