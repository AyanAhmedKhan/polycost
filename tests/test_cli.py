from __future__ import annotations

import csv
import io
import json

import pytest

from polycost.cli import main

pytest.importorskip("tiktoken")
UDHR = ["--source", "udhr"]


def run(capsys, *argv):
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_audit_text(capsys):
    code, out, _ = run(capsys, "audit", "--languages", "en,ta", "--models", "gpt-5.6-sol,gpt-4o-mini",
                       *UDHR)
    assert code == 0
    assert "Lowest input cost per 1k segments" in out
    assert "Tamil: gpt-4o-mini" in out  # the cheaper of two identical tokenizers
    assert "$ out/1k" in out


def test_csv_carries_its_caveats(capsys):
    code, out, err = run(capsys, "audit", "--languages", "en,ta", "--models", "gpt-6-luna",
                         "--source", "sample", "--format", "csv")
    rows = list(csv.DictReader(io.StringIO(out)))
    assert code == 0
    assert {r["illustrative_only"] for r in rows} == {"True"}
    assert {r["exact_tokenization"] for r in rows} == {"False"}
    assert "illustrative only" in err
    assert "approximate" in err


def test_context_shows_caveats(capsys):
    _, out, _ = run(capsys, "context", "--model", "claude-opus-5.6", "--languages", "en,ta",
                    "--source", "sample")
    assert "ILLUSTRATIVE ONLY" in out
    assert "~" in out
    assert "approximate" in out


def test_context_converts_a_chunk_size(capsys):
    _, out, _ = run(capsys, "context", "--model", "gpt-4o", "--languages", "en,ta", *UDHR,
                    "--chunk-tokens", "500", "--format", "json")
    table = json.loads(out)
    assert table["en"]["chunk_tokens"] == 500
    assert table["ta"]["chunk_tokens"] > 1000


def test_bill_uses_your_price(capsys):
    code, out, _ = run(capsys, "bill", "--models", "gpt-4o", "--price", "gpt-4o=1,2",
                       "--requests", "EN=1000", "--input-tokens", "1000", "--output-tokens", "500",
                       *UDHR, "--format", "json")
    assert code == 0
    assert json.loads(out)[0]["total"] == pytest.approx(2.0)


def test_own_corpus(capsys, tmp_path):
    path = tmp_path / "copy.csv"
    path.write_text("en,ta\nAdd to cart,கூடையில் சேர்\nPay now,இப்போது செலுத்து\n", encoding="utf-8")
    code, out, _ = run(capsys, "audit", "--languages", "en,ta", "--models", "gpt-4o",
                       "--corpus", str(path))
    assert code == 0
    assert "copy.csv (2 parallel segments)" in out
    assert "use at least 30" in out


@pytest.mark.parametrize(("argv", "message"), [
    (["audit", "--languages", "en,ta", "--models", "gpt-9000"], "error: unknown model 'gpt-9000'"),
    (["audit", "--languages", "ta", "--models", "gpt-4o"], "baseline 'en' must be one of"),
    (["audit", "--languages", "en,xx", "--models", "gpt-4o", *UDHR], "has no xx"),
    (["audit", "--languages", "en", "--models", "gpt-4o", "--price", "gpt-4=1,2"], "not among"),
    (["audit", "--languages", "en", "--models", "gpt-4o", "--corpus", "nope.csv"], "nope.csv"),
])
def test_mistakes_get_one_clear_line(capsys, argv, message):
    code, out, err = run(capsys, *argv)
    assert code == 1
    assert out == ""
    assert message in err
    assert "Traceback" not in err


@pytest.mark.parametrize("limit", ["0", "-5", "many"])
def test_limit_must_be_positive(capsys, limit):
    with pytest.raises(SystemExit):
        main(["audit", "--languages", "en", "--models", "gpt-4o", "--limit", limit])


def test_languages_lists_every_code(capsys):
    _, out, _ = run(capsys, "languages")
    assert "tam_Taml" in out
    assert "Odia" in out


def test_repeated_languages_in_requests_add_up(capsys):
    _, out, _ = run(capsys, "bill", "--models", "gpt-4o", "--requests", "en=90000,en=10000",
                    "--input-tokens", "10", "--output-tokens", "0", *UDHR, "--format", "json")
    assert json.loads(out)[0]["lines"][0]["requests"] == 100_000


def test_limit_applies_to_your_own_file(capsys, tmp_path):
    path = tmp_path / "big.csv"
    path.write_text("en,fr\n" + "yes,oui\n" * 50, encoding="utf-8")
    argv = ["audit", "--languages", "en,fr", "--models", "gpt-4o", "--corpus", str(path)]
    assert "(50 parallel segments)" in run(capsys, *argv)[1]
    assert "(5 parallel segments)" in run(capsys, *argv, "--limit", "5")[1]


def test_a_backend_without_a_key_does_not_stop_the_rest(capsys, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    code, out, _ = run(capsys, "audit", "--languages", "en,ta",
                       "--models", "gpt-4o,gemini/gemini-2.5-flash", *UDHR)
    assert code == 0
    assert "skipped gemini/gemini-2.5-flash: No Gemini API key found" in out
