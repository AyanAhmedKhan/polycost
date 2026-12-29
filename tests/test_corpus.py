"""Corpus loading and the alignment contract."""

from __future__ import annotations

import pytest

from polycost.corpus import (
    FLORES_CODES,
    CorpusUnavailable,
    from_file,
    from_texts,
    load_corpus,
    load_flores,
    load_sample,
    load_udhr,
    normalize_language,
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
    with pytest.raises(ValueError, match="segment 2 has languages"):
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
    with pytest.raises(ValueError, match="unknown source"):
        load_corpus(["en"], source="nonsense")


# --- bundled UDHR ---------------------------------------------------------


def test_udhr_is_complete_and_aligned():
    corpus = load_udhr()
    assert len(corpus) >= 40
    assert len(corpus.languages) == 39
    assert corpus.illustrative_only is False
    assert all(text.strip() for seg in corpus.segments for text in seg.values())


def test_udhr_text_is_composed():
    """Accents stored apart once made Vietnamese look twice as expensive as it is."""
    import unicodedata

    for seg in load_udhr().segments:
        for text in seg.values():
            assert unicodedata.is_normalized("NFC", text)


def test_every_short_code_is_bundled_or_known_missing():
    assert set(FLORES_CODES) - set(load_udhr().languages) == {"or", "as"}


@pytest.mark.parametrize(("given", "expected"), [
    ("EN", "en"), ("zh_CN", "zh"), ("zh-Hant", "zh-TW"), ("zh-TW", "zh-TW"), ("pt-BR", "pt"),
    ("en-US", "en"), ("hin_Deva", "hin_Deva"), ("xx", "xx"),
])
def test_language_codes_are_forgiving(given, expected):
    assert normalize_language(given) == expected


def test_auto_falls_back_to_udhr_and_says_why(monkeypatch):
    def unavailable(*args, **kwargs):
        raise CorpusUnavailable("needs a login")

    monkeypatch.setattr("polycost.corpus.load_flores", unavailable)
    corpus = load_corpus(["en", "ta"], limit=10)
    assert corpus.source == "udhr[:10]"
    assert "needs a login" in corpus.notes[0]


def fake_datasets(monkeypatch, load):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load))


def test_gated_flores_explains_the_login(monkeypatch):
    def gated(*args, **kwargs):
        raise RuntimeError("Dataset is a gated dataset on the Hub")

    fake_datasets(monkeypatch, gated)
    with pytest.raises(CorpusUnavailable, match="hf auth login"):
        load_flores(["en"])


def test_an_unfamiliar_dataset_layout_is_not_measured(monkeypatch):
    """A mirror without a sentence column used to have its row ids measured."""

    class Rows(dict):
        column_names = ("id", "url")

    fake_datasets(monkeypatch, lambda *a, **k: Rows(id=[1, 2], url=["a", "b"]))
    with pytest.raises(CorpusUnavailable, match="no 'sentence' or 'text' column"):
        load_flores(["en"])


# --- your own text --------------------------------------------------------


@pytest.mark.parametrize("bad", ["aaa", ["aaa"], {"en": "x"}])
def test_from_texts_rejects_the_wrong_shape(bad):
    with pytest.raises(TypeError):
        from_texts(bad)


def test_blank_translations_are_rejected():
    with pytest.raises(ValueError, match="segment 2 has no text for hi"):
        from_texts([{"en": "one", "hi": "एक"}, {"en": "two", "hi": " "}])


@pytest.mark.parametrize(("name", "content"), [
    ("t.csv", 'en,hi\n"one, two",एक\nthree,तीन\n'),
    ("t.json", '[{"en": "one, two", "hi": "एक"}, {"en": "three", "hi": "तीन"}]'),
    ("t.jsonl", '{"en": "one, two", "hi": "एक"}\n\n{"en": "three", "hi": "तीन"}\n'),
])
def test_from_file_reads_each_format(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8-sig")
    corpus = from_file(path)
    assert corpus.texts("en") == ["one, two", "three"]
    assert corpus.texts("hi") == ["एक", "तीन"]


@pytest.mark.parametrize(("name", "content"), [
    ("t.csv", "en,hi\none\n"), ("t.csv", "en,hi\none,एक,extra\n"), ("t.json", "{"), ("t.txt", "x"),
])
def test_bad_files_name_the_file(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    with pytest.raises(CorpusUnavailable, match=name):
        from_file(path)


@pytest.mark.parametrize(("given", "expected"), [
    ("zh-Hant-TW", "zh-TW"), ("zh-Hant-HK", "zh-TW"), ("zh-MO", "zh-TW"), ("zh-Hans-CN", "zh"),
    ("hi-Latn", "hi-Latn"), ("pa-Arab", "pa-Arab"),
])
def test_another_script_is_never_swapped_in(given, expected):
    assert normalize_language(given) == expected


def test_a_registered_alias_still_finds_the_bundled_text():
    register_language("pt-BR", "por_Latn")
    try:
        both = load_udhr(["pt-BR", "por_Latn", "pt"])
        assert both.texts("pt-BR") == both.texts("por_Latn") == both.texts("pt")
    finally:
        del FLORES_CODES["pt-BR"]


@pytest.mark.parametrize(("name", "content"), [
    ("t.csv", "en,fr\nline\u2028break,saut\u0085de ligne\n"),
    ("t.jsonl", '{"en": "line\u2028break", "fr": "saut\u0085de ligne"}\n'),
])
def test_unusual_line_characters_stay_inside_text(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content.encode())
    assert from_file(path).texts("en") == ["line\u2028break"]


@pytest.mark.parametrize(("typo", "code"), [("jp", "ja"), ("Hindi", "hi"), ("tamill", "ta")])
def test_language_typos_get_a_suggestion(typo, code):
    with pytest.raises(CorpusUnavailable, match=f"Did you mean {code}"):
        load_udhr(["en", typo])


def test_text_ruined_by_excel_is_refused(tmp_path):
    """Plain "CSV" turns Hindi into question marks, which once measured as cheap."""
    path = tmp_path / "ruined.csv"
    path.write_text("en,hi\nPay now,??? ????\nHelp?,???\n", encoding="utf-8")
    with pytest.raises(CorpusUnavailable, match="hi text is mostly question marks"):
        from_file(path)


@pytest.mark.parametrize("encoding", ["utf-16", "cp1252"])
def test_other_encodings_name_the_fix(tmp_path, encoding):
    path = tmp_path / "t.csv"
    path.write_bytes("en,fr\nclosed,fermé\n".encode(encoding))
    with pytest.raises(CorpusUnavailable, match="CSV UTF-8"):
        from_file(path)


def test_semicolon_csv_is_understood(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("en;de\nyes, please;ja, bitte\n", encoding="utf-8")
    assert from_file(path).texts("en") == ["yes, please"]
