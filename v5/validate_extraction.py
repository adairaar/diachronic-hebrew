"""
Check the Hebrew feature extraction against the corpus, independently.

Two silent defects have already been found in this extraction, both by accident.
The clause features were NaN in all 285 rows because a monkey-patched scope
lookup returned None, and the *terem* rate counted a lexeme that does not exist
because the ETCBC scheme writes tet as V and the query asked for T.  Neither was
caught by anything; one surfaced only because a reader asked why the dataset had
nulls.  Two found defects with no systematic search behind either is not a
reassuring base rate, and every number in the Hebrew half of the paper sits on
this layer.

So this file re-derives the named morphosyntactic features straight from BHSA
2021 and compares them with what the pipeline produced.  It deliberately shares
no code with chunk_extract.py or hebrew_reextract.py: it opens the corpus with
Text-Fabric itself, walks words by book, and counts.  A bug reproduced in both
places would have to be made twice, independently, in the same direction.

Three kinds of check, in increasing strength:

  external   lexeme totals against published concordance counts.  These are
             counts nobody in this project produced, so agreement is evidence
             about the corpus reading, not about our arithmetic.
  structural corpus-level totals -- words, clauses, verb forms -- which are
             published properties of BHSA and would move if the wrong version
             or the wrong node type were being read.
  internal   per-book rates recomputed here against the same rates aggregated
             from the pipeline's chunk table.  Book level rather than chunk
             level on purpose: the chunk boundaries come from the pipeline, so
             comparing at chunk level would let a boundary error cancel itself
             out on both sides.

A disagreement here is worth more than a passing check, so failures print the
book and both values rather than a summary.
"""
import os
import json
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from tf.fabric import Fabric

H = os.path.dirname(os.path.abspath(__file__))
LOC = "/root/text-fabric-data/github/ETCBC/bhsa/tf/2021"
CHUNKS = "/home/claude/chunk_features_500_v2.csv"

# Counts from Strong's concordance via biblehub, which is not derived from
# anything in this project.  BHSA is a tagging of BHS/Leningrad and Strong's
# numbering follows the same consonantal text, so these should agree exactly for
# unambiguous lexemes; a discrepancy of one or two would indicate a segmentation
# difference rather than an error.
PUBLISHED = {
    ">NKJ": (359, "Strong's H595 anoki"),
    ">NJ": (874, "Strong's H589 ani"),
}

# BHSA's own published corpus statistics for version 2021.
STRUCTURAL = {"word": 426590, "clause": 88131}

# feature in the pipeline's table -> how to count it here, per word node
NAMED = {
    "rate_wayyiqtol": ("vt", "wayq"),
    "rate_qatal": ("vt", "perf"),
    "rate_yiqtol": ("vt", "impf"),
    "rate_ptca": ("vt", "ptca"),
    "rate_inf_con": ("vt", "infc"),
    "rate_impv": ("vt", "impv"),
    "rate_qal": ("vs", "qal"),
    "rate_hiphil": ("vs", "hif"),
    "rate_piel": ("vs", "piel"),
    "rate_niphal": ("vs", "nif"),
    "rate_hithpael": ("vs", "hit"),
    "rate_ani": ("lex", ">NJ"),
    "rate_anochi": ("lex", ">NKJ"),
    "rate_asher": ("lex", ">CR"),
    "rate_ki": ("lex", "KJ"),
}

# The pipeline names chunks by book with a _cNN suffix; several books are split
# into parts that do not correspond to a BHSA book, and those cannot be checked
# at book level without re-deriving the split, which would import the thing
# under test.  They are reported as skipped rather than silently dropped.
# BHSA uses Latinate book names, so this mapping is not the identity for most
# entries.  Getting it wrong is silent: an unmatched name is simply not checked,
# and the first version of this file quietly validated ten books while appearing
# to validate eighteen.
BOOK_MAP = {
    "Amos": "Amos", "Hosea": "Hosea", "Micah": "Micha", "Nahum": "Nahum",
    "Habakkuk": "Habakuk", "Zephaniah": "Zephania", "Haggai": "Haggai",
    "Malachi": "Maleachi", "Joel": "Joel", "Obadiah": "Obadia",
    "Jonah": "Jona", "Ezekiel": "Ezechiel", "Lamentations": "Threni",
    "Esther": "Esther", "Ezra": "Esra", "Nehemiah": "Nehemia",
    "Daniel": "Daniel", "Ecclesiastes": "Ecclesiastes",
}


def load_api():
    tf = Fabric(locations=LOC, modules=[""], silent="deep")
    return tf.load("lex vt vs sp book chapter verse typ language", silent="deep")


def external_and_structural(api):
    F = api.F
    out, ok = {}, True

    n_word = len(list(F.otype.s("word")))
    n_clause = len(list(F.otype.s("clause")))
    print("  structural")
    for k, expect in STRUCTURAL.items():
        got = n_word if k == "word" else n_clause
        flag = "ok" if got == expect else "MISMATCH"
        if got != expect:
            ok = False
        print(f"    {k:<8} {got:>8}  expected {expect:>8}   {flag}")
        out[f"n_{k}"] = got

    # whole corpus, both languages: the published concordance counts are for
    # the whole book of Daniel too, so filtering here would break the comparison
    lex = Counter(F.lex.v(w) for w in F.otype.s("word"))
    print("\n  external (published concordance counts)")
    for k, (expect, src) in PUBLISHED.items():
        got = lex.get(k, 0)
        flag = "ok" if got == expect else "MISMATCH"
        if got != expect:
            ok = False
        print(f"    {k:<6} {got:>6}  expected {expect:>6}  {flag:<9} {src}")
        out[k] = dict(counted=got, published=expect)

    # the lexeme the second bug was about
    out["VRM/"] = lex.get("VRM/", 0)
    print(f"\n    VRM/ (terem) {out['VRM/']:>4}   "
          f"[T-spelled TRM/ would be {lex.get('TRM/', 0)}, which is why the "
          f"first query found nothing]")
    return out, ok


def book_rates(api):
    """Per-book counts of every named feature, straight from the corpus.

    Aramaic is excluded.  The first run of this check flagged fourteen Daniel
    features at once, several of them by exactly the same 134.9%, and a constant
    factor across features that share nothing but a denominator is a denominator
    problem.  Daniel is 4,560 Aramaic words against 3,512 Hebrew ones, and the
    pipeline had correctly kept only the Hebrew while this check was dividing by
    both.  The defect was in the checker, which is the outcome one hopes for but
    should not assume.
    """
    F, L = api.F, api.L
    per = defaultdict(Counter)
    words = defaultdict(int)
    for w in F.otype.s("word"):
        if F.language.v(w) != "Hebrew":
            continue
        b = F.book.v(L.u(w, "book")[0])
        words[b] += 1
        c = per[b]
        for name, (feat, val) in NAMED.items():
            if getattr(F, feat).v(w) == val:
                c[name] += 1
    return per, words


def compare(per, words):
    D = pd.read_csv(CHUNKS)
    D["book"] = D["unit"].str.replace(r"_c\d+$", "", regex=True)
    print(f"\n  internal (per-book rates, pipeline vs re-derivation)\n")
    print(f"    {'book':<14}{'feature':<18}{'pipeline':>10}{'here':>10}"
          f"{'rel diff':>10}")
    rows, worst, checked, bad = [], 0.0, 0, 0
    skipped = []
    for pb, bhsa in sorted(BOOK_MAP.items()):
        sub = D[D.book == pb]
        if not len(sub) or bhsa not in per:
            skipped.append(pb)
            continue
        n = sub["n_words"].sum()
        for name in NAMED:
            if name not in sub.columns:
                continue
            # the table stores per-chunk rates per 1000 words; weight by chunk
            # length to recover the book rate the corpus itself implies
            pipe = float((sub[name] * sub["n_words"]).sum() / n)
            here = 1000.0 * per[bhsa][name] / words[bhsa]
            denom = max(abs(here), 1e-9)
            rel = abs(pipe - here) / denom
            checked += 1
            worst = max(worst, rel)
            rows.append(dict(book=pb, feature=name, pipeline=pipe, here=here,
                             rel=rel))
            if rel > 0.05:
                bad += 1
                print(f"    {pb:<14}{name:<18}{pipe:>10.3f}{here:>10.3f}"
                      f"{rel:>10.1%}   <-- check")
    if not bad:
        print("    every comparison agrees to within 5%")
    print(f"\n    {checked} comparisons over {len(BOOK_MAP) - len(skipped)} "
          f"books, {bad} outside 5%, largest relative difference {worst:.1%}")
    if skipped:
        print(f"    not checked (absent from the chunk table): "
              f"{', '.join(skipped)}")

    # Fixed-size chunking discards the remainder at the end of each contiguous
    # stretch of text, so the pipeline's word total for a book is slightly below
    # the corpus total and its rates are those of a slightly different sample.
    # If that is what the residual differences are, the books with the largest
    # word deficit should be the books with the largest disagreement.
    print(f"\n    words retained by the pipeline against words in the corpus\n")
    print(f"    {'book':<14}{'pipeline':>10}{'corpus':>9}{'dropped':>9}"
          f"{'max diff':>10}")
    deficit = []
    for pb, bhsa in sorted(BOOK_MAP.items()):
        sub = D[D.book == pb]
        if not len(sub) or bhsa not in words:
            continue
        p_n, c_n = int(sub["n_words"].sum()), words[bhsa]
        d = 1 - p_n / c_n
        mx = max((r["rel"] for r in rows if r["book"] == pb), default=0.0)
        deficit.append((d, mx, pb))
        if d > 0.015 or mx > 0.03:
            print(f"    {pb:<14}{p_n:>10}{c_n:>9}{d:>9.1%}{mx:>10.1%}")
    # A correlation over these points would read +1.00, but only because one
    # book has any deficit at all and the rest sit on top of each other at the
    # origin; that is leverage, not evidence.  The honest statement is the
    # coincidence of the two extremes.
    defs = np.array([d for d, _, _ in deficit])
    difs = np.array([m for _, m, _ in deficit])
    names = [b for _, _, b in deficit]
    print(f"\n    word deficit across {len(defs)} books: median "
          f"{np.median(defs):.2%}, max {defs.max():.2%}")
    worst_def = names[int(np.argmax(defs))]
    worst_dif = names[int(np.argmax(difs))]
    print(f"    largest deficit: {worst_def}.  largest disagreement: "
          f"{worst_dif}.  {'same book' if worst_def == worst_dif else 'DIFFERENT BOOKS'}")
    return rows, worst, checked, bad


def main():
    print("\nvalidating the Hebrew extraction against BHSA 2021\n")
    api = load_api()
    ext, ok = external_and_structural(api)
    per, words = book_rates(api)
    rows, worst, checked, bad = compare(per, words)

    out = dict(structural_and_external=ext, all_external_ok=ok,
               n_comparisons=checked, n_outside_5pct=bad,
               worst_relative_difference=worst,
               comparisons=rows)
    dst = os.path.join(H, "results", "validate_extraction.json")
    json.dump(out, open(dst, "w"), indent=1)
    print(f"\n  wrote {dst}\n")
    return 0 if (ok and bad == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
