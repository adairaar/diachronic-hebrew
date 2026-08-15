"""
Find the tics that inflate this draft, so the compression pass has a worklist.

Machine-assisted prose has recognisable habits, and this manuscript has been
written with heavy machine assistance.  The habits are not errors -- each
sentence is defensible on its own -- but they accumulate into length that
carries no information.  Four families, in rough order of how much they cost:

  restatement   a table, then a paragraph that says the table again in words.
                The most expensive habit, because it duplicates whole passages.
  forced        "not X but Y", "X is not a defect, it is a limitation".  The
  contrast      contrast is manufactured to give a flat statement some shape.
  throat        "it is worth noting", "it should be said", "importantly".  Words
  clearing      spent announcing that a point is coming.
  closers       a final sentence that restates the paragraph as an epigram.
                Recognisable by beginning with "That is", "This is", "Which is"
                and adding no new fact.

The script flags candidates; it does not edit.  Every hit needs a human decision,
because the same construction is sometimes the clearest way to say a thing --
the point is to see them all at once rather than one at a time.
"""
import os
import re
import sys

H = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(H, "PAPER_DRAFT.md")

PATTERNS = [
    ("forced-contrast", re.compile(
        r"\b(is|are|was|were) not (a |an |the )?\w+[^.;]{0,60}?,? (but|it is|they are)\b",
        re.I)),
    ("not-merely", re.compile(r"\bnot (merely|simply|just|only) \w+", re.I)),
    ("throat-clearing", re.compile(
        r"\b(it is (worth|important|useful|notable|instructive)"
        r"|it should be (said|noted|stated)"
        r"|importantly|notably|crucially|significantly,"
        r"|what matters (here )?is)\b", re.I)),
    ("epigram-closer", re.compile(
        r"(?:^|\. )(That is|This is|Which is|That was) (what|why|the|precisely)"
        r"[^.]{0,90}\.", re.M)),
    ("which-is-the", re.compile(
        r", which is (what|why|the|precisely|exactly)\b", re.I)),
    ("rather-than-pair", re.compile(
        r"\brather than\b[^.;]{0,50}\brather than\b", re.I)),
    ("em-dash-aside", re.compile(r"—[^—\n]{5,90}—")),
    ("bold-lead-in", re.compile(r"^\*\*[^*]{3,60}\*\*[.,:]", re.M)),
    ("hedge-stack", re.compile(
        r"\b(somewhat|arguably|perhaps|possibly|to some extent)\b[^.]{0,40}"
        r"\b(somewhat|arguably|perhaps|possibly|may|might)\b", re.I)),
]


def sections(text):
    """Word count per heading, to find where the bulk actually is."""
    out, cur, buf = [], "(front matter)", []
    for line in text.splitlines():
        if line.startswith("#"):
            out.append((cur, len(" ".join(buf).split())))
            cur, buf = line.lstrip("# ").strip(), []
        else:
            buf.append(line)
    out.append((cur, len(" ".join(buf).split())))
    return out


def main():
    text = open(SRC, encoding="utf-8").read()
    body = text.split("## 8. References")[0]
    lines = body.splitlines()
    print(f"\n  {len(body.split())} words before the references\n")

    print("  heaviest sections")
    for name, n in sorted(sections(body), key=lambda t: -t[1])[:12]:
        print(f"    {n:>6}  {name[:64]}")

    print("\n  candidates")
    total = 0
    for label, pat in PATTERNS:
        hits = []
        for i, line in enumerate(lines, 1):
            for m in pat.finditer(line):
                hits.append((i, m.group(0)[:88].replace("\n", " ")))
        total += len(hits)
        print(f"\n  {label}  ({len(hits)})")
        for i, h in hits[:14]:
            print(f"    L{i:>4}  {h}")
        if len(hits) > 14:
            print(f"    ... {len(hits) - 14} more")
    print(f"\n  {total} candidates total\n")


if __name__ == "__main__":
    main()
