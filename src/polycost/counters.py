"""Shared machinery for network-backed token counters.

A remote counter has two problems a local tokenizer does not:

*Fixed overhead.*  The endpoint usually counts more than the text -- a BOS
marker, a role wrapper, message scaffolding.  Measuring one short string
reveals that constant, and subtracting it makes every reading honest.

*Round trips.*  Counting a 200-segment corpus one string at a time is 200
requests.  Joining segments with a separator and subtracting its cost collapses
that to a handful.

The separator matters.  A bare newline looks natural and is wrong: most
vocabularies hold ``".\\n"`` as one token, so subtracting the newline removes a
real token from nearly every sentence.  That loss is the same number of tokens
in every language, which means it does *not* cancel in a ratio -- it hit English
hardest and overstated everyone else by about 2%.  A space before the newline
keeps the full stop out of the merge.  Checked against counting each segment
alone on FLORES-200 in English, Hindi, Japanese and Tamil, with the tokenizers
of GPT-3.5, GPT-4o, Llama 3.1, Qwen 3.5, Gemma 3, Mistral Nemo and DeepSeek V4,
the difference was zero.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Generic, TypeVar

#: Joined between batched segments. See the module docstring before changing it.
BATCH_SEPARATOR = " \n"

#: A string that is one token in every vocabulary, used to calibrate. The empty
#: string would be simpler, but servers reject it or quietly replace it.
_PROBE = "a"

Client = TypeVar("Client")


class CalibratedCounter(ABC):
    """Token counter over a remote endpoint, with overhead calibrated away.

    Subclasses implement :meth:`_raw_count`. Everything else -- calibration,
    caching, batching -- is handled here so every backend shares one tested
    implementation.

    Args:
        batch: join segments into one request per batch. Disable to spend one
            request per segment instead.
        batch_size: most segments per request.
        batch_chars: most characters per request, so a batch stays well inside
            the context window. A longer single segment is still sent alone.
    """

    def __init__(
        self, batch: bool = True, batch_size: int = 50, batch_chars: int = 20_000
    ) -> None:
        if batch_size < 1 or batch_chars < 1:
            raise ValueError("batch_size and batch_chars must be at least 1")
        self.batch = batch
        self.batch_size = batch_size
        self.batch_chars = batch_chars
        self._calibration: tuple[int, int] | None = None
        self._lock = threading.Lock()
        self._cache: dict[str, int] = {}

    @abstractmethod
    def _raw_count(self, text: str) -> int:
        """Uncalibrated token count for ``text`` straight from the endpoint."""

    def _too_long(self, exc: Exception) -> bool:
        """Whether ``exc`` means the prompt did not fit in the context window."""
        return False

    def _calibrate(self) -> tuple[int, int]:
        """``(request overhead, separator cost)``, measured once.

        A failure here propagates. Guessing would corrupt every later number.
        """
        with self._lock:
            if self._calibration is None:
                one = self._raw_count(_PROBE)
                two = self._raw_count(_PROBE + BATCH_SEPARATOR + _PROBE)
                self._calibration = (one - 1, two - one - 1)
            return self._calibration

    def __call__(self, text: str) -> int:
        if not text:
            return 0
        if text not in self._cache:
            overhead, _ = self._calibrate()
            self._cache[text] = max(0, self._raw_count(text) - overhead)
        return self._cache[text]

    def count_total(self, texts: list[str]) -> int:
        """Total tokens across ``texts``, batching when enabled."""
        texts = [t for t in texts if t]
        if not self.batch:
            return sum(self(t) for t in texts)
        return sum(self._count_batch(b) for b in self._batches(texts))

    def _batches(self, texts: list[str]) -> list[list[str]]:
        batches: list[list[str]] = []
        chars = 0
        for t in texts:
            full = batches and (
                len(batches[-1]) >= self.batch_size or chars + len(t) > self.batch_chars
            )
            if not batches or full:
                batches.append([])
                chars = 0
            batches[-1].append(t)
            chars += len(t)
        return batches

    def _count_batch(self, texts: list[str]) -> int:
        if len(texts) == 1:
            return self(texts[0])
        overhead, separator = self._calibrate()
        try:
            raw = self._raw_count(BATCH_SEPARATOR.join(texts))
        except Exception as exc:
            if not self._too_long(exc):
                raise
            half = len(texts) // 2
            return self._count_batch(texts[:half]) + self._count_batch(texts[half:])
        return max(0, raw - overhead - (len(texts) - 1) * separator)


class Clients(Generic[Client]):
    """Which client each registered model of one backend talks to.

    Registering a model with its own key or address binds that client to it, so
    a later registration cannot redirect earlier models -- or send their text --
    somewhere else.
    """

    def __init__(self, factory: Callable[[], Client]) -> None:
        self._factory = factory
        self._default: Client | None = None
        self._bound: dict[str, Client] = {}

    @property
    def default(self) -> Client:
        if self._default is None:
            self._default = self._factory()
        return self._default

    @default.setter
    def default(self, client: Client | None) -> None:
        self._default = client
        self._bound.clear()

    def peek(self) -> Client:
        """The default client, without keeping a new one: its key may be set later."""
        return self._default or self._factory()

    def bind(self, model: str, client: Client) -> None:
        self._bound[model] = client

    def for_model(self, model: str) -> Client:
        return self._bound.get(model) or self.default
