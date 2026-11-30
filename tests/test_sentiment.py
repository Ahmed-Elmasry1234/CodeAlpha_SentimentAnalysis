import pandas as pd
import pytest

from src.data import modelling_frame
from src.insights import wilson_interval
from src.lexicon import emotions, vader_label
from src.model import candidates
from src.text import normalize, strip_noise


def test_cleaning_removes_links_and_mentions():
    assert normalize("@united WHY?! http://t.co/x &amp; again") == "why?! & again"
    assert strip_noise("@AA Great") == "Great"


def test_vader_labels():
    assert vader_label("I love this, excellent service!") == "positive"
    assert vader_label("Horrible, awful experience.") == "negative"
    assert vader_label("The flight leaves at 5.") == "neutral"


def test_emotions_handle_negation_and_domain_words():
    assert emotions("I am happy")["joy"] == 1
    assert emotions("I am not happy")["joy"] == 0
    assert not emotions("@united gate LAX")


def test_modelling_frame_prevents_duplicate_text():
    raw = pd.DataFrame({
        "tweet_id": [1, 2, 3, 4, 5, 6],
        "text": ["@a thanks", "@b thanks", "ok", "@c ok", "@d", "late again"],
        "airline_sentiment": ["positive", "positive", "neutral", "positive", "neutral", "negative"],
    })
    result = modelling_frame(raw)
    # "ok" has conflicting labels and "@d" is empty after cleaning.
    assert result.clean.tolist() == ["thanks", "late again"]


def test_every_candidate_can_learn():
    texts = ["great great flight", "awful delay awful", "what time is it"] * 6
    labels = ["positive", "negative", "neutral"] * 6
    for model in candidates().values():
        assert list(model.fit(texts, labels).predict(texts[:3])) == labels[:3]


def test_wilson_interval():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.404, abs=1e-3) and high == pytest.approx(0.596, abs=1e-3)
