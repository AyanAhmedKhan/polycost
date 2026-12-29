"""Batching must give the count of each segment alone, on real tokenizers.

The one-token-per-character stubs elsewhere cannot catch a separator that merges
with punctuation, which is how a 2% bias once shipped.
"""

from __future__ import annotations

import pytest

from polycost import load_udhr
from polycost.counters import CalibratedCounter

tiktoken = pytest.importorskip("tiktoken")


class TiktokenEndpoint(CalibratedCounter):
    """Behaves like a remote endpoint that wraps every prompt in five tokens."""

    def __init__(self, encoding, **kwargs):
        super().__init__(**kwargs)
        self.encoding = tiktoken.get_encoding(encoding)
        self.requests = 0

    def _raw_count(self, text):
        self.requests += 1
        return 5 + len(self.encoding.encode(text, disallowed_special=()))


@pytest.mark.parametrize("encoding", ["o200k_base", "cl100k_base"])
@pytest.mark.parametrize("lang", ["en", "hi", "ja", "ta", "ar", "ru", "th", "zh"])
def test_batching_matches_counting_each_segment(encoding, lang):
    texts = load_udhr([lang]).texts(lang)
    counter = TiktokenEndpoint(encoding)
    exact = [len(counter.encoding.encode(t)) for t in texts]
    assert counter.count_total(texts) == pytest.approx(sum(exact), rel=0.002)
    assert counter.requests < 10


def test_full_stops_survive_batching():
    assert TiktokenEndpoint("o200k_base").count_total(["Done."] * 50) == 100


def test_a_failed_calibration_is_not_guessed():
    class Broken(CalibratedCounter):
        def _raw_count(self, text):
            raise RuntimeError("503")

    with pytest.raises(RuntimeError, match="503"):
        Broken().count_total(["one", "two"])


def test_long_segments_limit_the_batch():
    counter = TiktokenEndpoint("o200k_base", batch_chars=100)
    counter.count_total(["word " * 15] * 6)  # 75 characters each
    assert counter.requests == 3  # two to calibrate, then one cached segment


def test_batch_size_must_be_positive():
    with pytest.raises(ValueError, match="at least 1"):
        TiktokenEndpoint("o200k_base", batch_size=0)
