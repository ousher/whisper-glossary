"""
build_glossary.py — build the glossary FROM your own transcripts.

This is the half that makes the whole thing work. A glossary you write by hand
describes the vocabulary you had on the day you wrote it. Ours was a constant
in the source for two months and by the end it named none of the people
actually being spoken about — while the transcripts sitting next to it named
them hundreds of times.

So: derive it. Run this over your accumulated transcripts, look at what it
proposes, and keep what is right.

    python build_glossary.py transcripts.jsonl --lang cs > glossary.txt

Input is one JSON object per line with a "text" field (and optionally "lang").
Plain text files work too — one utterance per line.

🔴 It PROPOSES. You decide. Anything this prints goes into the decoder's prompt,
so a wrong entry actively biases every future transcript toward a mistake.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Words that look like proper nouns or jargon but are just sentence starts.
# Extend for your language — this is deliberately small, not a stopword list.
SENTENCE_STARTERS = {
    "cs": {"Ale", "Tak", "Když", "Protože", "Takže", "Jenom", "Prostě", "Hele",
           "Jasně", "Dobře", "Vlastně", "Nicméně", "Samozřejmě", "Podle", "Proto"},
    "de": {"Aber", "Dann", "Weil", "Also", "Doch", "Jedoch", "Deshalb", "Trotzdem",
           "Natürlich", "Eigentlich", "Vielleicht", "Zuerst", "Danach"},
    "en": {"But", "Then", "Because", "So", "However", "Actually", "Obviously",
           "Basically", "Anyway", "Still", "Also", "Maybe"},
}

TOKEN = re.compile(r"\b[\w][\w'’-]{2,}\b", re.UNICODE)


def read_lines(path: Path) -> list[dict]:
    out = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        if raw.startswith("{"):
            try:
                out.append(json.loads(raw))
                continue
            except json.JSONDecodeError:
                pass
        out.append({"text": raw})
    return out


def candidates(records: list[dict], lang: str, min_count: int) -> list[tuple[str, int]]:
    """Terms that recur AND look like names or jargon rather than ordinary words.

    Two signals, both cheap:
      - capitalised mid-sentence  → proper noun the decoder will get wrong
      - ALLCAPS or CamelCase      → acronym or product name
    Frequency alone is useless: the commonest words are the ones Whisper
    already knows.
    """
    starters = SENTENCE_STARTERS.get(lang, set())
    counts: Counter[str] = Counter()

    for r in records:
        if lang and r.get("lang") and r["lang"] != lang:
            continue
        text = r.get("text") or ""
        for sentence in re.split(r"[.!?…]\s+", text):
            toks = TOKEN.findall(sentence)
            for i, t in enumerate(toks):
                mid = i > 0                      # not the first word of a sentence
                capitalised = t[:1].isupper() and not t.isupper()
                allcaps = t.isupper() and len(t) >= 2
                camel = bool(re.match(r"^[A-Z][a-z]+[A-Z]", t))
                if t in starters:
                    continue
                if (capitalised and mid) or allcaps or camel:
                    counts[t] += 1

    return [(t, n) for t, n in counts.most_common() if n >= min_count]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transcripts", type=Path, help="jsonl with .text, or plain text")
    ap.add_argument("--lang", default="", help="filter to this language code")
    ap.add_argument("--min-count", type=int, default=3,
                    help="how often a term must recur (default 3)")
    ap.add_argument("--max-terms", type=int, default=60,
                    help="cap: the prompt is not free, keep it tight (default 60)")
    ap.add_argument("--preamble", default="",
                    help='e.g. "Transcript of a technical discussion."')
    ap.add_argument("--counts", action="store_true",
                    help="print occurrence counts to stderr for review")
    a = ap.parse_args()

    if not a.transcripts.exists():
        print(f"no such file: {a.transcripts}", file=sys.stderr)
        return 2

    recs = read_lines(a.transcripts)
    cand = candidates(recs, a.lang, a.min_count)[:a.max_terms]

    if not cand:
        print(f"nothing recurred {a.min_count}+ times in {len(recs)} records — "
              f"try --min-count 2, or you may not have enough transcripts yet",
              file=sys.stderr)
        return 1

    if a.counts:
        print(f"# {len(recs)} records → {len(cand)} candidates", file=sys.stderr)
        for t, n in cand:
            print(f"{n:5}  {t}", file=sys.stderr)

    parts = []
    if a.preamble:
        parts.append(a.preamble.rstrip(".") + ".")
    parts.append("Terms: " + ", ".join(t for t, _ in cand) + ".")
    print(" ".join(parts))

    print(f"\n# 🔴 REVIEW THIS BEFORE USING IT. Every term here biases every future\n"
          f"#    transcript. A wrong entry does active harm, not nothing.\n"
          f"#    Derived from {len(recs)} records"
          f"{f' (lang={a.lang})' if a.lang else ''}, min-count {a.min_count}.",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
