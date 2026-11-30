"""Lexicon methods: VADER polarity and NRC emotion detection."""
from __future__ import annotations

import re
from collections import Counter

from nrclex import NRCLex
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .text import normalize, strip_noise

EMOTIONS = ["anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust"]
NEGATORS = {"not", "no", "never", "without", "cannot", "can't", "don't", "doesn't", "didn't",
            "isn't", "wasn't", "won't", "aren't", "ain't"}
# Words that carry no emotion in airline tweets although the general lexicon tags them
# (for example "united" is an airline and "lax" is an airport).
DOMAIN_STOPWORDS = {"united", "gate", "crew", "pilot", "flying", "lax", "airport", "destination",
                    "terminal", "departure", "board", "system", "trip", "leave", "change", "time",
                    "pay", "money", "credit"}
ALIASES = {"delayed": "delay", "delays": "delay"}
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")

_vader = SentimentIntensityAnalyzer()
_lexicon = NRCLex().__lexicon__


def vader_score(text: str) -> float:
    return _vader.polarity_scores(strip_noise(text))["compound"]


def vader_label(text: str, threshold: float = 0.05) -> str:
    score = vader_score(text)
    if score >= threshold:
        return "positive"
    if score <= -threshold:
        return "negative"
    return "neutral"


def emotions(text: str, window: int = 2) -> Counter:
    """Count NRC emotions, skipping words shortly after a negator ("not happy")."""
    tokens = TOKEN.findall(normalize(text))
    counts: Counter = Counter()
    for i, word in enumerate(tokens):
        if word in DOMAIN_STOPWORDS or NEGATORS.intersection(tokens[max(0, i - window):i]):
            continue
        counts.update(e for e in _lexicon.get(ALIASES.get(word, word), []) if e in EMOTIONS)
    return counts
