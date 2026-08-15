"""
Extract the Deuteronomistic History in the corpus's own feature space.

The affinity test has to run on the same features as everything else in the
paper, which means the 602-column matrix built by chunk_extract_big.py, not the
64 hand-built morphosyntactic rates.  This script reuses that extractor's own
chunk_feats() and rebuilds its vocabulary the same way, so the DtrH columns are
the identical measurements under the identical names.

Two details matter for comparability.

  vocabulary  top-K lexemes, POS tags, phrase types and so on are counted over
              the whole BHSA corpus, not over the units being extracted, so
              adding Joshua-Kings does not shift the feature definitions out
              from under the existing matrix.
  ctyp        the published matrix drops the clause-type and clause-bigram
              columns, for the reason documented in chunk_extract_big.py.  The
              same columns are dropped here, so the two files line up.

Joshua, Judges, Samuel and Kings have never been extracted before; they are not
in the dated corpus because their dates are exactly what is disputed.  That is
why they are usable here: nothing in the model has ever seen them.
"""
import os
import importlib.util as ilu
import collections
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
OUT = "/home/claude/dtr_big_500.csv"
TARGET = 500
K_LEX = 250

_s = ilu.spec_from_file_location("cb", "/home/claude/chunk_extract_big.py")
CB = ilu.module_from_spec(_s)
_s.loader.exec_module(CB)

# BHSA names on the right.  DtrH is the four-book composite; the individual
# books are extracted too, because "Kings looks Deuteronomistic" and "the whole
# History looks Deuteronomistic" are different claims and the second should not
# be allowed to hide a book that does not.
UNITS = {
    "Joshua": [("Josua", [(1, 24)])],
    "Judges": [("Judices", [(1, 21)])],
    "Samuel": [("Samuel_I", [(1, 31)]), ("Samuel_II", [(1, 24)])],
    "Kings":  [("Reges_I", [(1, 22)]), ("Reges_II", [(1, 25)])],
    "DtrH":   [("Josua", [(1, 24)]), ("Judices", [(1, 21)]),
               ("Samuel_I", [(1, 31)]), ("Samuel_II", [(1, 24)]),
               ("Reges_I", [(1, 22)]), ("Reges_II", [(1, 25)])],
}


def main():
    api = CB.load()
    F = api.F
    allw = [w for w in F.otype.s("word") if F.language.v(w) == "Hebrew"]
    top_lex = [k for k, _ in collections.Counter(
        F.lex.v(w) for w in allw).most_common(K_LEX)]
    top_pos = [k for k, _ in collections.Counter(
        F.sp.v(w) for w in allw).most_common(14)]
    ph = list(F.otype.s("phrase")); cl = list(F.otype.s("clause"))
    top_typ = [k for k, _ in collections.Counter(
        F.typ.v(p) for p in ph).most_common(12)]
    top_fun = [k for k, _ in collections.Counter(
        F.function.v(p) for p in ph).most_common(16)]
    top_rela = [k for k, _ in collections.Counter(
        F.rela.v(c) for c in cl).most_common(12)]
    top_ctyp = [k for k, _ in collections.Counter(
        F.typ.v(c) for c in cl).most_common(14)]

    L = api.L
    rows = []
    for uid, spec in UNITS.items():
        words = CB.unit_words(api, spec)
        if not words:
            print(f"  !! no words for {uid}")
            continue
        verses, cur, curv = [], [], None
        for w in words:
            v = L.u(w, "verse"); v = v[0] if v else None
            if v != curv and cur:
                verses.append(cur); cur = []
            curv = v; cur.append(w)
        if cur:
            verses.append(cur)
        chunks, buf = [], []
        for v in verses:
            buf.extend(v)
            if len(buf) >= TARGET:
                chunks.append(buf); buf = []
        if buf:
            if chunks and len(buf) < TARGET * 0.5:
                chunks[-1].extend(buf)
            else:
                chunks.append(buf)
        for i, ch in enumerate(chunks):
            fe = CB.chunk_feats(ch, api, top_lex, top_pos, top_typ, top_fun,
                                top_rela, top_ctyp)
            rows.append(dict(chunk_id=f"{uid}_c{i:03d}", unit=uid,
                             date_bce=None, genre="narrative", register=None,
                             n_words=len(ch), **fe))
        print(f"  {uid:<10}{len(words):>7} words -> {len(chunks):>3} chunks",
              flush=True)

    D = pd.DataFrame(rows)
    drop = [c for c in D.columns if c.startswith(("ctyp_", "cb_"))]
    D.drop(columns=drop).to_csv(OUT, index=False)
    print(f"\n  {len(D)} chunks, {D.shape[1]-len(drop)} columns -> {OUT}")


if __name__ == "__main__":
    main()
