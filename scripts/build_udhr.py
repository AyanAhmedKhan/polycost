"""Rebuild src/polycost/data/udhr.json from the "UDHR in XML" project.

    git clone https://github.com/eric-muller/udhr
    python scripts/build_udhr.py path/to/udhr/data/udhr

Segments are the paragraphs of articles 1-30. Where one translation splits an
article differently from the others, that article becomes a single segment in
every language, so alignment never depends on guesswork. Segments where any
translation is missing text or carries extra (judged by length against its own
average) are dropped for all languages.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

FILES = {
    "en": "eng", "es": "spa", "fr": "fra", "de": "deu_1996", "pt": "por_BR", "pt-PT": "por_PT",
    "it": "ita", "nl": "nld", "ru": "rus", "uk": "ukr", "pl": "pol", "tr": "tur", "vi": "vie",
    "id": "ind", "th": "tha", "ja": "jpn", "ko": "kor", "zh": "cmn_hans", "zh-TW": "cmn_hant",
    "ar": "arb", "fa": "pes_1", "he": "heb", "hi": "hin", "bn": "ben", "ta": "tam", "te": "tel",
    "mr": "mar", "gu": "guj", "kn": "kan", "ml": "mal", "pa": "pan", "ur": "urd", "ne": "nep",
    "si": "sin", "sw": "swh", "yo": "yor", "ha": "hau_NG", "am": "amh", "zu": "zul",
}


def clean(text: str) -> str:
    """Composed characters, as keyboards produce them; some files store accents apart."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def articles(path: Path) -> dict[int, list[str]]:
    root = ET.parse(path).getroot()
    ns = re.match(r"\{.*\}", root.tag).group(0)
    out = {}
    for article in root.iter(f"{ns}article"):
        paras = [clean("".join(p.itertext())) for p in article.iter(f"{ns}para")]
        out[int(article.get("number"))] = [p for p in paras if p]
    return out


def main(source: str) -> None:
    texts = {lang: articles(Path(source) / f"udhr_{name}.xml") for lang, name in FILES.items()}
    segments = {lang: [] for lang in FILES}
    for number in range(1, 31):
        aligned = len({len(t[number]) for t in texts.values()}) == 1
        for lang, t in texts.items():
            segments[lang] += t[number] if aligned else [" ".join(t[number])]
    total = {lang: sum(map(len, s)) for lang, s in segments.items()}

    def faithful(i: int) -> bool:
        """Every translation of segment i is about as long as that language usually is."""
        ratios = (
            (len(s[i]) / len(segments["en"][i])) / (total[lang] / total["en"])
            for lang, s in segments.items()
        )
        return all(0.4 < r < 2.4 for r in ratios)

    keep = [i for i in range(len(segments["en"])) if faithful(i)]
    print("dropped segments:", sorted(set(range(len(segments["en"]))) - set(keep)))
    segments = {lang: [s[i] for i in keep] for lang, s in segments.items()}
    counts = {len(s) for s in segments.values()}
    assert len(counts) == 1 and all(all(s) for s in segments.values())
    out = Path(__file__).parents[1] / "src/polycost/data/udhr.json"
    out.write_text(
        json.dumps(
            {
                "title": "Universal Declaration of Human Rights, articles 1-30",
                "source": "Translations published by the Office of the United Nations High "
                "Commissioner for Human Rights (OHCHR), https://www.ohchr.org",
                "transcription": "UDHR in XML, https://github.com/eric-muller/udhr",
                "segments": segments,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{len(FILES)} languages, {counts.pop()} segments each, {out.stat().st_size:,} bytes")


if __name__ == "__main__":
    main(sys.argv[1])
