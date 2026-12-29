"""Parallel corpora -- the measurement substrate.

Every number polycost reports is a comparison of *the same meaning* expressed
in different languages.  That requires a parallel corpus; without one, token
counts across languages are not comparable and any "multiplier" is noise.

Three sources, plus your own text:

``udhr``
    The Universal Declaration of Human Rights, bundled: 37 languages, no
    download and no login.  Real measurements, in a formal legal register.

``flores``
    FLORES-200 (Meta, CC-BY-SA 4.0): 200+ languages, professionally translated
    news and travel text, ~1000 segments per split.  The larger and more varied
    choice.  Needs the ``flores`` extra, and since late 2026 a free Hugging Face
    login with the dataset's terms accepted.

``sample``
    One segment per language.  A smoke test, far too small to measure anything;
    results are stamped ``illustrative_only``.

:func:`from_texts` and :func:`from_file` take your own translations, which beat
all three.
"""

from __future__ import annotations

import csv
import difflib
import io
import json
import re
import warnings
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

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
    "ha": "hau_Latn", "am": "amh_Ethi", "zu": "zul_Latn", "zh-TW": "zho_Hant",
}

#: Other ways people write the same code, in lower case.
_ALIASES = {
    "zh-cn": "zh", "zh-sg": "zh", "zh-hans": "zh", "cmn": "zh",
    "zh-tw": "zh-TW", "zh-hk": "zh-TW", "zh-mo": "zh-TW", "zh-hant": "zh-TW",
    "pt-br": "pt", "pt-pt": "pt-PT", "iw": "he", "in": "id",
}

#: Languages written without whitespace word boundaries. For these, any
#: "tokens per word" metric is meaningless, which is why polycost anchors on
#: parallel segments instead of words.
NO_WHITESPACE_SEGMENTATION = frozenset({"ja", "zh", "zh-TW", "th", "lo", "km", "my"})

#: Gated: needs a Hugging Face login with the dataset's terms accepted.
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
    #: Things a reader of the results should know about how this was loaded.
    notes: tuple[str, ...] = ()

    @property
    def languages(self) -> list[str]:
        return sorted(self.segments[0]) if self.segments else []

    def texts(self, language: str) -> list[str]:
        """All segments for one language, in alignment order."""
        try:
            return [s[language] for s in self.segments]
        except KeyError:
            raise CorpusUnavailable(
                f"language {language!r} not in corpus (have: {', '.join(self.languages)}). "
                "Columns are named by language code, such as en or hi"
            ) from None

    def __len__(self) -> int:
        return len(self.segments)


def register_language(short_code: str, flores_code: str) -> None:
    """Teach polycost a language code it does not already know."""
    FLORES_CODES[short_code] = flores_code


def normalize_language(code: str) -> str:
    """The code polycost uses for ``code``: ``"EN"``, ``"zh_CN"`` and ``"pt-BR"`` all work.

    Codes it does not know come back unchanged, so the loader can explain.
    """
    if re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", code) or code in FLORES_CODES:
        return code
    tidy = code.strip().replace("_", "-").lower()
    if tidy in _ALIASES:
        return _ALIASES[tidy]
    base, *subtags = tidy.split("-")
    script = next((t for t in subtags if len(t) == 4 and t.isalpha()), None)
    if script:  # zh-Hant-HK is zh-Hant; hi-Latn is not Hindi as we have it
        return _ALIASES.get(f"{base}-{script}", code)
    return next((c for c in (tidy, base) if c in FLORES_CODES), code)  # en-US, es-MX


def load_udhr(languages: list[str] | None = None, limit: int | None = None) -> ParallelCorpus:
    """Load the bundled Universal Declaration of Human Rights.

    Args:
        languages: short or FLORES codes. Defaults to every bundled language.
        limit: cap segments; ``None`` uses all of them.
    """
    _check_limit(limit)
    raw = json.loads(
        resources.files("polycost.data").joinpath("udhr.json").read_text(encoding="utf-8")
    )["segments"]
    by_flores = {FLORES_CODES[code]: code for code in raw if code in FLORES_CODES}
    languages = list(raw) if languages is None else languages
    keys = {
        lang: lang if lang in raw else by_flores.get(FLORES_CODES.get(lang, lang))
        for lang in languages
    }
    missing = [lang for lang, key in keys.items() if key is None]
    if missing:
        raise CorpusUnavailable(
            f"the bundled corpus has no {', '.join(missing)}.{_did_you_mean(missing)} "
            f"It covers {', '.join(sorted(raw))}. "
            "Use source='flores' or your own text for other languages."
        )
    columns = [raw[keys[lang]][:limit] for lang in languages]
    segments = [dict(zip(languages, row, strict=True)) for row in zip(*columns, strict=True)]
    return ParallelCorpus(segments, source=f"udhr[:{len(segments)}]")


def _did_you_mean(codes: list[str]) -> str:
    """`` Did you mean ja?`` for ``jp``, ``Japanese`` or ``japanes``."""
    from .report import LANGUAGE_NAMES

    names = {name.lower(): code for code, name in LANGUAGE_NAMES.items()}
    names |= {"jp": "ja", "cn": "zh", "kr": "ko", "ua": "uk", "gr": "el", "farsi": "fa"}
    found = []
    for code in codes:
        for near in difflib.get_close_matches(code.lower(), names, n=1, cutoff=0.8):
            found.append(names[near])
    return f" Did you mean {', '.join(found)}?" if found else ""


def _check_limit(limit: int | None) -> None:
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")


def load_sample(languages: list[str] | None = None) -> ParallelCorpus:
    """Load the bundled single-segment corpus. Smoke tests only."""
    raw = json.loads(
        resources.files("polycost.data")
        .joinpath("sample_parallel.json")
        .read_text(encoding="utf-8")
    )
    segments = raw["segments"]
    if languages is not None:
        missing = [lang for lang in languages if lang not in segments[0]]
        if missing:
            raise CorpusUnavailable(
                f"bundled sample has no {', '.join(missing)}. "
                f"It covers only {', '.join(sorted(segments[0]))}. "
                "Use source='udhr' or 'flores' for more languages."
            )
        segments = [{lang: s[lang] for lang in languages} for s in segments]
    warnings.warn(
        "Using the bundled sample corpus: 1 segment per language. Results are "
        "illustrative only. Use source='udhr' or 'flores' for real measurements.",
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
    _check_limit(limit)
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise CorpusUnavailable(
            "the FLORES-200 corpus needs the datasets library. "
            'Install: pip install "polycost[flores]"'
        ) from exc

    unknown = [
        lang
        for lang in languages
        if lang not in FLORES_CODES and not re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", lang)
    ]
    if unknown:
        raise CorpusUnavailable(
            f"no FLORES code known for {', '.join(unknown)}.{_did_you_mean(unknown)} "
            "Pass the FLORES code directly (e.g. 'hin_Deva') or call register_language()."
        )

    per_lang: dict[str, list[str]] = {}
    for lang in languages:
        code = FLORES_CODES.get(lang, lang)
        try:
            ds = load_dataset(dataset, code, split=split)
        except Exception as exc:
            if "gated" in str(exc).lower() or "authenticated" in str(exc).lower():
                raise CorpusUnavailable(
                    f"{dataset} needs a free Hugging Face login: accept its terms at "
                    f"https://huggingface.co/datasets/{dataset}, then run `hf auth login`"
                ) from exc
            raise CorpusUnavailable(
                f"could not load {dataset}/{code} split={split}: {exc}"
            ) from exc
        column = next((c for c in ("sentence", "text") if c in ds.column_names), None)
        if column is None:
            raise CorpusUnavailable(
                f"{dataset} has no 'sentence' or 'text' column (found: {', '.join(ds.column_names)})"
            )
        rows = ds[column]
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

    ``source="auto"`` prefers FLORES-200 and otherwise uses the bundled UDHR,
    noting why, so a fresh install gives real measurements straight away.
    """
    if source == "flores":
        return load_flores(languages, **kwargs)
    if source == "udhr":
        return load_udhr(languages, **kwargs)
    if source == "sample":
        if set(kwargs) - {"limit"}:
            raise TypeError(f"source='sample' takes no {', '.join(set(kwargs) - {'limit'})}")
        return load_sample(languages)
    if source != "auto":
        raise ValueError(f"unknown source {source!r}; use 'auto', 'udhr', 'flores' or 'sample'")
    try:
        return load_flores(languages, **kwargs)
    except CorpusUnavailable as exc:
        flores_problem = str(exc)
    try:
        corpus = load_udhr(languages, kwargs.get("limit"))
    except CorpusUnavailable as exc:
        raise CorpusUnavailable(f"{exc} FLORES-200 was not available either: {flores_problem}") from None
    note = f"measured on the bundled UDHR text; for the larger FLORES-200 corpus: {flores_problem}"
    return ParallelCorpus(corpus.segments, source=corpus.source, notes=(note,))


def from_texts(segments: list[dict[str, str]], source: str = "user") -> ParallelCorpus:
    """Build a corpus from your own aligned translations.

    The most accurate option: measuring your real product copy beats measuring
    news sentences from FLORES.
    """
    if isinstance(segments, (str, dict)):
        raise TypeError("segments must be a list of dicts, e.g. [{'en': 'Hi', 'ta': 'வணக்கம்'}]")
    segments = list(segments)
    if not segments:
        raise ValueError("need at least one aligned segment")
    for i, seg in enumerate(segments, start=1):
        if not isinstance(seg, dict):
            raise TypeError(f"segment {i} is a {type(seg).__name__}, expected a dict of language: text")
        if set(seg) != set(segments[0]):
            raise ValueError(
                f"segment {i} has languages {sorted(seg)}, expected {sorted(segments[0])}"
            )
        blank = [
            lang for lang, text in seg.items() if not isinstance(text, str) or not text.strip()
        ]
        if blank:
            raise ValueError(f"segment {i} has no text for {', '.join(blank)}")
    for lang in segments[0]:
        text = "".join(seg[lang] for seg in segments)
        damaged = sum(text.count(c) for c in "?\ufffd")
        if damaged > 0.3 * len(text):
            raise ValueError(
                f"the {lang} text is mostly question marks, so it was damaged when it was "
                "saved. In Excel choose 'CSV UTF-8 (Comma delimited)'"
            )
    return ParallelCorpus(segments, source=source)


def from_file(path: str | Path) -> ParallelCorpus:
    """Load your own translations from a ``.csv``, ``.json`` or ``.jsonl`` file.

    A CSV has one column per language, with the codes as its header. JSON is a
    list of ``{"en": ..., "ta": ...}`` objects; JSONL is one such object a line.
    """
    path = Path(path)
    kind = path.suffix.lower()
    try:
        text = path.read_text(encoding="utf-8-sig")
        if kind == ".csv":
            # Not splitlines(): it also breaks on characters that belong in text.
            header = text.split("\n", 1)[0]
            delimiter = next((d for d in ",;\t" if d in header), ",")  # ; in much of Europe
            reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
            segments = list(reader)
            for row, seg in enumerate(segments, start=1):
                if None in seg:
                    raise CorpusUnavailable(
                        f"{path.name}: segment {row} has more cells than the header. Put "
                        'double quotes around text that contains a comma'
                    )
        elif kind == ".json":
            segments = json.loads(text)
        elif kind == ".jsonl":
            segments = [json.loads(line) for line in text.split("\n") if line.strip()]
        else:
            raise CorpusUnavailable(f"{path.name}: expected a .csv, .json or .jsonl file")
        return from_texts(segments, source=path.name)
    except UnicodeDecodeError as exc:
        raise CorpusUnavailable(
            f"{path.name} is not UTF-8. In Excel, save it as 'CSV UTF-8 (Comma delimited)'"
        ) from exc
    except (OSError, TypeError, ValueError) as exc:
        raise CorpusUnavailable(f"could not use {path}: {exc}") from exc
