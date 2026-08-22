"""Shared machinery for network-backed token counters.

A remote counter has two problems a local tokenizer does not:

*Fixed overhead.*  The endpoint usually counts more than the text -- a BOS
marker, a role wrapper, message scaffolding.  Measuring the empty string once
reveals that constant, and subtracting it makes short strings honest.

*Round trips.*  Counting a 200-segment corpus one string at a time is 200
requests.  Joining them with a separator and correcting for it collapses that
to a handful.

Both corrections are exact whenever the endpoint's overhead is constant and the
separator tokenizes independently.  The residual error is sub-token noise where
BPE merges across a join -- and since the identical joining is applied to every
language, it very largely cancels in the cross-language ratios polycost
reports.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

#: Joined between batched segments. A bare newline is a single token in nearly
#: every vocabulary, which keeps the correction small and stable.
BATCH_SEPARATOR = "\n"


class CalibratedCounter(ABC):
    """Token counter over a remote endpoint, with overhead calibrated away.

    Subclasses implement :meth:`_raw_count`. Everything else -- calibration,
    caching, batching -- is handled here so every backend shares one tested
    implementation.

    Args:
        batch: join segments into one request per ``batch_size``. Disable to
            spend one request per segment and remove even sub-token noise.
        batch_size: segments per request when batching.
    """

    def __init__(self, batch: bool = True, batch_size: int = 50) -> None:
        self.batch = batch
        self.batch_size = batch_size
        self._overhead: int | None = None
        self._separator_cost: int | None = None
        self._cache: dict[str, int] = {}

    @abstractmethod
    def _raw_count(self, text: str) -> int:
        """Uncalibrated token count for ``text`` straight from the endpoint."""

    def _calibrate(self) -> None:
        """Measure fixed request overhead and separator cost, once."""
        if self._overhead is not None:
            return
        try:
            self._overhead = self._raw_count("")
        except Exception:  # noqa: BLE001 - backend-specific; see comment below
            # Some endpoints reject an empty payload. Assume no overhead and
            # accept a possible constant offset rather than failing outright;
            # a constant offset cancels in the ratios anyway.
            self._overhead = 0
        self._separator_cost = max(0, self._raw_count(BATCH_SEPARATOR) - self._overhead)

    def __call__(self, text: str) -> int:
        if text in self._cache:
            return self._cache[text]
        self._calibrate()
        assert self._overhead is not None
        n = max(0, self._raw_count(text) - self._overhead)
        self._cache[text] = n
        return n

    def count_total(self, texts: list[str]) -> int:
        """Total tokens across ``texts``, batching when enabled."""
        if not texts:
            return 0
        self._calibrate()
        assert self._overhead is not None and self._separator_cost is not None

        if not self.batch:
            return sum(self(t) for t in texts)

        total = 0
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start : start + self.batch_size]
            raw = self._raw_count(BATCH_SEPARATOR.join(chunk))
            total += raw - self._overhead - (len(chunk) - 1) * self._separator_cost
        return max(0, total)
