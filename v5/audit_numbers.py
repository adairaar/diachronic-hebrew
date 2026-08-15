"""
Trace every numeric claim in the paper back to a results file.

The motivation is empirical rather than theoretical.  Three separate numbers in
this draft turned out not to reproduce: a register-centre baseline quoted as MAE
60 and r 0.931 that was actually 77 and 0.891, a set of Hurvitz statistics that
moved twice as extraction bugs were fixed, and two tables that had no script
behind them at all.  Each was found by accident.  This script looks on purpose.

The method is deliberately blunt.  Every number in results/*.json is flattened
into an index, keyed by the value rounded to each plausible precision.  Every
number in the paper is then looked up in that index at the precision it is
printed to.  A claim that matches some stored value is very unlikely to be
invented; a claim that matches nothing is either derived, prose, or wrong, and
only the last of those is interesting.

What this does NOT do is verify that a matched number is matched to the *right*
result.  MAE 89 might match a stored 89 from an unrelated fit.  The output is
therefore a worklist, not a certificate: it narrows several hundred numbers to
the few dozen that need a human to look at them.

Usage:

    python audit_numbers.py            # summary plus the unmatched worklist
    python audit_numbers.py --all      # every claim with its matches
"""
import os
import re
import sys
import csv
import json
import glob

H = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(H, "results")
PAPER = os.path.join(H, "paper", "body.tex")

# Numbers that are not measurements and would swamp the report.  Years appear
# constantly as dates; section and table numbers are structural; the small
# integers are counts of things like "three considerations".
IGNORE_CONTEXT = re.compile(
    r"(BCE|CE\b|§|Table|Figure|Fig\.|century|centuries|chapter|ch\.)",
    re.I)


def flatten(obj, path=""):
    """Yield (dotted-path, float) for every number anywhere in a JSON tree."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{path}[{i}]")
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        yield path, float(obj)


def build_index():
    """value-at-precision -> list of sources.

    A stored 0.4291 is indexed at 0.429, 0.43 and 0.4, because the paper may
    quote it to any of those.  Indexing only the full value would miss every
    rounded citation, which is most of them.
    """
    idx = {}
    n_files, n_vals = 0, 0
    # Superseded runs are kept on disk for provenance but must not be indexed.
    # Leaving them in silently rescued a stale claim: the Hebrew floor was
    # quoted as 2.00 in the text and drawn as 1.75 in the figure, and the audit
    # called the 2.00 "matched" because detectability_hebrew_v1.json still held
    # the old value.  A superseded file is not a source.
    stale = re.compile(r"_(v\d+|old|fine|pilot\d*)\.json$")
    for p in sorted(glob.glob(os.path.join(RES, "*.json"))):
        if stale.search(os.path.basename(p)):
            continue
        try:
            j = json.load(open(p))
        except Exception:
            continue
        n_files += 1
        base = os.path.basename(p)
        for path, v in flatten(j):
            n_vals += 1
            for d in range(0, 5):
                idx.setdefault(round(v, d), set()).add(f"{base}:{path}")
            # percentages and proportions are quoted both ways
            for d in range(0, 4):
                idx.setdefault(round(v * 100, d), set()).add(
                    f"{base}:{path} (x100)")
    return idx, n_files, n_vals


NUM = re.compile(r"(?<![\w.])([+-]?\d+(?:\.\d+)?)(?![\w])")


def claims(text):
    """Every number in the paper, with the line it sits on.

    U+2212 MINUS SIGN is normalized to ASCII hyphen first.  Without this every
    negative correlation in the paper is read as positive, which does not merely
    lose matches -- it silently *finds* the wrong ones, matching a printed
    -0.752 against a stored +0.752 and reporting agreement.
    """
    # LaTeX, not markdown, since body.tex became the source.  Two conventions
    # would otherwise wreck the tokenizer: "Isaiah 1--39" reads as a negative
    # 39, and "$-$0.745" loses its sign and matches a stored +0.745.
    text = text.replace("−", "-")
    text = text.replace("$-$", "-")
    text = re.sub(r"(?<=\d)--(?=\d)", "\u2013", text)      # ranges, not minus
    text = text.replace("--", " ")                        # remaining en-dashes
    out = []
    for ln, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith(("![", "<!--")):
            continue
        for m in NUM.finditer(line):
            raw = m.group(1)
            try:
                v = float(raw)
            except ValueError:
                continue
            dec = len(raw.split(".")[1]) if "." in raw else 0
            ctx = line[max(0, m.start() - 45):m.end() + 45].strip()
            out.append(dict(line=ln, raw=raw, val=v, dec=dec, ctx=ctx))
    return out


def interesting(c):
    """Filter out structure, years and bare small counts."""
    v, dec = c["val"], c["dec"]
    if IGNORE_CONTEXT.search(c["ctx"]) and dec == 0:
        return False
    if dec == 0 and abs(v) <= 20:          # "three of the four", n = 17, etc.
        return False
    if dec == 0 and 1500 <= abs(v) <= 2100:  # publication years
        return False
    return True


def main(show_all=False):
    idx, n_files, n_vals = build_index()
    text = open(PAPER, encoding="utf-8").read()
    cs = claims(text)
    live = [c for c in cs if interesting(c)]

    matched, unmatched = [], []
    for c in live:
        hits = idx.get(round(c["val"], c["dec"]), set())
        (matched if hits else unmatched).append((c, sorted(hits)[:3]))

    print(f"index: {n_vals} values from {n_files} result files")
    print(f"paper: {len(cs)} numbers, {len(live)} after filtering structure")
    print(f"       {len(matched)} match a stored value, "
          f"{len(unmatched)} do not\n")

    if show_all:
        for c, hits in matched:
            print(f"  L{c['line']:>4} {c['raw']:>10}  {hits[0]}")
        print()

    print("UNMATCHED -- each needs a source or a correction:\n")
    seen = set()
    for c, _ in unmatched:
        key = (c["raw"], c["ctx"][:40])
        if key in seen:
            continue
        seen.add(key)
        print(f"  L{c['line']:>4} {c['raw']:>10}   {c['ctx']}")


if __name__ == "__main__":
    main("--all" in sys.argv)
