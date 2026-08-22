"""Parallel corpora -- the measurement substrate.

Every number polycost reports is a comparison of *the same meaning* expressed
in different languages.  That requires a parallel corpus; without one, token
counts across languages are not comparable and any "multiplier" is noise.

Two sources:

``flores``
    FLORES-200 (Meta, CC-BY-SA 4.0): 200+ languages, professionally translated,
    ~1000 segments per split.  The right choice for real numbers.  Needs the
    ``flores`` extra and a network fetch on first use.

``sample``
    A single bundled segment per language (UDHR Article 1).  Enough to smoke
    test an install offline, far too small to measure anything.  Using it emits
    a warning and stamps ``illustrative_only`` on the result.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from importlib import resources

#: Short code -> FLORES-200 code. Extend via ``register_language``.
FLORES_CODES: dict[str, str] = {
    "en": "eng_Latn", "es": "spa_Latn", "fr": "fra_Latn", "de": "deu_Latn",
    "pt": "por_Latn", "it": "ita_Latn", "nl": "nld_Latn", "ru": "rus_Cyrl",
    "uk": "ukr_Cyrl", "pl": "pol_Latn", "tr": "tur_Latn", "vi": "vie_Latn",
    "id": "ind_Latn", "th": "tha_Thai", "ja": "jpn_Jpan", "ko": "kor_Hang",
    "zh": "zho_Hans", "ar": "arb_Arab", "fa": "pes_Arab", "he": "heb_Hebr",
    "hi": "hin_Deva", "bn": "ben_Beng", "ta": "tam_Taml", "te": "tel_Telu",
    "mr": "mar_Deva", "gu": "guj_Gujr", "kn": "kan_Knda", "ml": "mal_Mlym",
    "pa": "pan_Guru", "ur": "urd_Arab", "or": "ory_Orya", "as": "asm_Beng",
    "ne": "npi_Deva", "si": "sin_Sinh", "sw": "swh_Latn", "yo": "yor_Latn",
    "ha": "hau_Latn", "am": "amh_Ethi", "zu": "zul_Latn",
}

#: Languages written without whitespace word boundaries. For these, any
#: "tokens per word" metric is meaningless, which is why polycost anchors on
#: parallel segments instead of words.
NO_WHITESPACE_SEGMENTATION = frozenset({"ja", "zh", "th", "lo", "km", "my"})

#: Verified loadable with datasets 5.x on 2026-08-22. Note that
#: ``Muennighoff/flores200`` is script-based and no longer loads (datasets
#: dropped script support), and ``openlanguagedata/flores_plus`` -- the
#: official successor -- is gated and needs a Hub login plus accepted terms.
DEFAULT_FLORES_DATASET = "facebook/flores"


class CorpusUnavailable(RuntimeError):
    """The requested corpus could not be loaded."""


@dataclass(frozen=True)
class ParallelCorpus:
    """Aligned segments across languages.

    ``segments[i][lang]`` is the same meaning as ``segments[i][other_lang]``.
    """

    segments: list[dict[str, str]]
    source: str
    illustrative_only: bool = False

    @property
    def languages(self) -> list[str]:
        return sorted(self.segments[0]) if self.segments else []

    def texts(self, language: str) -> list[str]:
        """All segments for one language, in alignment order."""
        try:
            return [s[language] for s in self.segments]
        except KeyError:
            raise CorpusUnavailable(
                f"language {language!r} not in corpus (have: {', '.join(self.languages)})"
            ) from None

    def __len__(self) -> int:
        return len(self.segments)


def register_language(short_code: str, flores_code: str) -> None:
    """Teach polycost a language code it does not already know."""
    FLORES_CODES[short_code] = flores_code


def load_sample(languages: list[str] | None = None) -> ParallelCorpus:
    """Load the bundled single-segment corpus. Smoke tests only."""
    raw = json.loads(
        resources.files("polycost.data")
        .joinpath("sample_parallel.json")
        .read_text(encoding="utf-8")
    )
    segments = raw["segments"]
    if languages is not None:
        missing = [l for l in languages if l not in segments[0]]
        if missing:
            raise CorpusUnavailable(
                f"bundled sample has no {', '.join(missing)}. "
                f"It covers only {', '.join(sorted(segments[0]))}. "
                "Use source='flores' for full language coverage."
            )
        segments = [{l: s[l] for l in languages} for s in segments]
    warnings.warn(
        "Using the bundled sample corpus: 1 segment per language. Results are "
        "illustrative only. Install the flores extra for real measurements: "
        "pip install 'polycost[flores]'",
        UserWarning,
        stacklevel=2,
    )
    return ParallelCorpus(segments, source="sample:udhr-art1", illustrative_only=True)


def load_flores(
    languages: list[str],
    split: str = "dev",
    limit: int | None = 200,
    dataset: str = DEFAULT_FLORES_DATASET,
) -> ParallelCorpus:
    """Load aligned FLORES-200 segments for ``languages``.

    Args:
        languages: short codes (``"hi"``) or FLORES codes (``"hin_Deva"``).
        split: FLORES split, ``"dev"`` (997 segments) or ``"devtest"``.
        limit: cap segments for speed; ``None`` uses the whole split.
        dataset: Hub dataset id, overridable if the default moves.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise CorpusUnavailable(
            "the FLORES-200 corpus needs the datasets library. "
            "Install: pip install 'polycost[flores]'"
        ) from exc

    unknown = [l for l in languages if l not in FLORES_CODES and "_" not in l]
    if unknown:
        raise CorpusUnavailable(
            f"no FLORES code known for {', '.join(unknown)}. "
            "Pass the FLORES code directly (e.g. 'hin_Deva') or call register_language()."
        )

    per_lang: dict[str, list[str]] = {}
    for lang in languages:
        code = FLORES_CODES.get(lang, lang)
        try:
            ds = load_dataset(dataset, code, split=split)
        except Exception as exc:
            raise CorpusUnavailable(
                f"could not load {dataset}/{code} split={split}: {exc}. "
                "If this is a script-support or gating error, try another "
                "mirror via dataset=, e.g. 'openlanguagedata/flores_plus' "
                "(gated: needs `huggingface-cli login` and accepted terms)."
            ) from exc
        rows = ds["sentence"] if "sentence" in ds.column_names else ds[ds.column_names[0]]
        per_lang[lang] = list(rows if limit is None else rows[:limit])

    # Alignment is only guaranteed across the overlapping prefix.
    n = min(len(v) for v in per_lang.values())
    segments = [{lang: per_lang[lang][i] for lang in languages} for i in range(n)]
    return ParallelCorpus(segments, source=f"flores200:{split}[:{n}]")


def load_corpus(
    languages: list[str],
    source: str = "auto",
    **kwargs,
) -> ParallelCorpus:
    """Load a parallel corpus.

    ``source="auto"`` prefers FLORES-200 and falls back to the bundled sample
    when it is unavailable, so a fresh install always runs.
    """
    if source == "flores":
        return load_flores(languages, **kwargs)
    if source == "sample":
        return load_sample(languages)
    if source != "auto":
        raise ValueError(f"unknown source {source!r}; use 'auto', 'flores' or 'sample'")
    try:
        return load_flores(languages, **kwargs)
    except CorpusUnavailable:
        return load_sample(languages)


def from_texts(segments: list[dict[str, str]], source: str = "user") -> ParallelCorpus:
    """Build a corpus from your own aligned translations.

    The most accurate option: measuring your real product copy beats measuring
    news sentences from FLORES.
    """
    if not segments:
        raise ValueError("need at least one aligned segment")
    langs = set(segments[0])
    for i, seg in enumerate(segments):
        if set(seg) != langs:
            raise ValueError(f"segment {i} has languages {sorted(seg)}, expected {sorted(langs)}")
    return ParallelCorpus(list(segments), source=source)
