"""Text preparation."""
from __future__ import annotations

import html
import re

URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
SPACES = re.compile(r"\s+")


def strip_noise(text: str) -> str:
    """Remove links and @mentions but keep case and punctuation (VADER uses both)."""
    text = html.unescape(str(text))
    text = MENTION.sub(" ", URL.sub(" ", text))
    return SPACES.sub(" ", text).strip()


def normalize(text: str) -> str:
    """Lower-case version for machine-learning features.

    Mentions are removed so the model cannot learn which airline "is usually bad".
    """
    return strip_noise(text).lower().replace("’", "'")
