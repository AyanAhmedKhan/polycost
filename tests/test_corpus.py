"""Corpus loading and the alignment contract."""

from __future__ import annotations

import pytest

from polycost.corpus import (
    FLORES_CODES,
    CorpusUnavailable,
    from_texts,
    load_sample,
    register_language,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def test_sample_covers_multiple_scripts():
    corpus = load_sample()
    for lang in ("en", "hi", "ta", "ja", "zh", "ar", "ko", "bn"):
        assert lang in corpus.languages


def test_sample_is_marked_illustrative():
    assert load_sample().illustrative_only is True


def test_language_subset_is_respected():
    corpus = load_sample(["en", "hi"])
    assert corpus.languages == ["en", "hi"]


def test_texts_returns_aligned_order():
    corpus = from_texts([
        {"en": "one", "hi": "एक"},
        {"en": "two", "hi": "दो"},
    ])
    assert corpus.texts("en") == ["one", "two"]
    assert len(corpus) == 2


def test_missing_language_is_a_clear_error():
    corpus = from_texts([{"en": "one", "hi": "एक"}])
    with pytest.raises(CorpusUnavailable, match="not in corpus"):
        corpus.texts("ta")


def test_misaligned_segments_are_rejected():
    """The whole method depends on alignment, so this must fail loudly."""
    with pytest.raises(ValueError, match="segment 1 has languages"):
        from_texts([
            {"en": "one", "hi": "एक"},
            {"en": "two"},  # missing hi
        ])


def test_empty_corpus_rejected():
    with pytest.raises(ValueError, match="at least one"):
        from_texts([])


def test_flores_codes_cover_major_indic_languages():
    for lang in ("hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "pa", "ur"):
        assert lang in FLORES_CODES


def test_register_language_extends_the_map():
    register_language("xx", "xxx_Test")
    assert FLORES_CODES["xx"] == "xxx_Test"
    del FLORES_CODES["xx"]


def test_unknown_source_rejected():
    from polycost.corpus import load_corpus

    with pytest.raises(ValueError, match="unknown source"):
        load_corpus(["en"], source="nonsense")
