"""
Does the model reproduce affinities that scholars established without it?

The paper's negative result is about DATING.  Its positive capability is
DISCRIMINATION: books separate from one another at 0.87 to 1.00, including books
thirty-five years apart in the same genre.  A negative result is easier to
believe from an instrument that has been shown to work on something, so this
script points the discrimination capability at two claims the field settled long
before anyone counted anything.

  1  The prose sermons in Jeremiah -- chapters 7, 11, 17-18, 21, 24-29, 32-45,
     52 -- have been assigned to a Deuteronomistic hand since Mowinckel's
     C source.  If that is a stylistic fact and not only a theological one,
     those chunks should sit nearer Deuteronomy than nearer the poetic oracles
     of the same book.
  2  The Deuteronomistic History -- Joshua, Judges, Samuel, Kings -- is held to
     share a hand or a school with Deuteronomy.  Its chunks should sit nearer
     Deuteronomy than nearer P, JE, or the prophetic and post-exilic books.

Neither is a test of authorship, and the script does not claim one.  Nearest
centroid in feature space measures stylistic affinity, and affinity has several
possible causes.  Which is why the design carries three controls.

  genre       Deuteronomy is law and speech, DtrH is narrative, Jeremiah's
              prose is sermonic.  A hit could be "these are all prose" rather
              than "these are all Deuteronomistic".  So the reference set
              includes other prose of other schools -- P, JE, Chronicles,
              Ezra-Nehemiah, Esther -- and the question is which prose is
              nearest, not whether prose is nearer than poetry.
  chance      with k references, a random chunk lands nearest any given one
              about 1/k of the time.  The rate is compared against that, and
              against a permutation null that shuffles the reference labels.
  contrast    Jer_oracle is in the reference set.  If the Jeremiah prose
              chunks were merely Jeremian they would go there, and the D
              result would be an artifact of the book they come from.  That
              they can go to their own book and do not is the load-bearing
              observation.

Everything is computed on the CORRECTED feature extraction, since the clause
features -- nominal clauses, casus pendens, weqatal/wayyiqtol -- are exactly the
ones a Deuteronomistic prose style would show up in, and they were blank in the
original run.
"""
import os
import json
import importlib.util as ilu
import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(H, "results")
TF_PATH = os.path.expanduser("~/text-fabric-data/github/ETCBC/bhsa/tf/2021")
HB = "/mnt/user-data/uploads/Diachronic Hebrew/hebrew"
TARGET = 500
OUT_CSV = "/home/claude/dtr_chunks_500_v2.csv"

_r = ilu.spec_from_file_location("rx", os.path.join(H, "hebrew_reextract.py"))
RX = ilu.module_from_spec(_r)
_r.loader.exec_module(RX)
ex = RX.ex

# Deuteronomistic History, added because the existing extraction has no
# Joshua-Kings at all.  BHSA book names on the right.
DTRH = {
    "Joshua":   [("Josua",     [(1, 24)])],
    "Judges":   [("Judices",   [(1, 21)])],
    "Samuel":   [("Samuel_I",  [(1, 31)]), ("Samuel_II", [(1, 24)])],
    "Kings":    [("Reges_I",   [(1, 22)]), ("Reges_II",  [(1, 25)])],
}
DTRH_ALL = [("Josua", [(1, 24)]), ("Judices", [(1, 21)]),
            ("Samuel_I", [(1, 31)]), ("Samuel_II", [(1, 24)]),
            ("Reges_I", [(1, 22)]), ("Reges_II", [(1, 25)])]

EXTRA = dict(DTRH)
EXTRA["DtrH"] = DTRH_ALL


def extract(spec_map):
    api = ex.load_bhsa(TF_PATH)
    F, L, T = api.F, api.L, api.T
    rows = []
    for uid, spec in spec_map.items():
        ex.words_for_ranges = RX.ORIG_WFR
        words = []
        for book, ranges in spec:
            words.extend(RX.ORIG_WFR(book, ranges, F, L, T))
        if not words:
            print(f"  !! no words for {uid}")
            continue
        verses, cur, curv = [], [], None
        for w in words:
            v = L.u(w, "verse")
            v = v[0] if v else None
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
            ex.words_for_ranges = lambda *a, _c=ch, **k: _c
            f = ex.extract_unit(f"{uid}_c{i}", [("x", [])], F, L, T)
            if f is None:
                continue
            f = {k: v for k, v in f.items()
                 if k not in ("id", "label", "n_words")}
            f.update(RX.clause_features(ch, F, L))
            from collections import Counter
            lc = Counter(F.lex.v(w) for w in ch)
            f["rate_terem"] = lc.get(RX.TEREM_LEX, 0) / len(ch) * 1000.0
            rows.append(dict(chunk_id=f"{uid}_c{i:03d}", unit=uid,
                             n_words=len(ch), **f))
        ex.words_for_ranges = RX.ORIG_WFR
        print(f"  {uid:<12}{len(words):>7} words -> {len(chunks):>3} chunks",
              flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT_CSV, index=False)
    print(f"\n  {len(D)} chunks -> {OUT_CSV}")
    return D


# ---------------------------------------------------------------- affinity
META = {"chunk_id", "unit", "date_bce", "genre", "register", "n_words",
        "sigma", "book", "n_clauses", "date_ce"}

# The reference set.  Deliberately mixed in genre and period so that "nearest
# reference" is a choice among schools rather than a choice between prose and
# poetry.
REFS = ["D_source", "P_source", "JE_source", "Jer_oracle", "Ezekiel",
        "Isaiah_1", "Chronicles", "Nehemiah", "Esther", "Ezra"]

# Deuteronomy is speech and law almost throughout, so a narrative query cannot
# land on it whatever its school.  D_Frame (Deut 1-11, 27-31, 33-34) is the
# narrative and parenetic framing; D_Code (12-26) is the law.  Splitting them
# turns "is DtrH Deuteronomistic" into a question a narrative text can answer.
REFS_FORM = ["D_Frame", "D_Code", "JE_source", "P_source", "Chronicles",
             "Esther", "Ezra", "Nehemiah", "Jer_oracle", "Ezekiel"]
QUERIES = ["Jer_DTR", "DtrH", "Joshua", "Judges", "Samuel", "Kings"]


def affinity(frames, refs=REFS, queries=QUERIES, seed=0):
    D = pd.concat(frames, ignore_index=True)
    feats = sorted(set(D.columns) - META)
    X = D[feats].astype(float)
    good = (X.std() > 0) & (X.isna().mean() < 0.2)
    X = X.loc[:, good.values]
    X = ((X - X.mean()) / X.std()).fillna(0.0)
    F = X.values
    unit = D.unit.values
    print(f"\n{F.shape[1]} features, {len(D)} chunks")

    have = [r for r in refs if (unit == r).sum() > 0]
    cent = {r: F[unit == r].mean(0) for r in have}
    rng = np.random.default_rng(seed)

    out = {}
    print(f"\n  {'query':<12}{'n':>4}  nearest reference (share of chunks)")
    for q in queries:
        m = unit == q
        if not m.sum():
            print(f"  {q:<12}   -- not extracted")
            continue
        hits = []
        for i in np.where(m)[0]:
            # a query drawn from a reference unit must not be scored against a
            # centroid computed with itself in it
            d = {}
            for r in have:
                mask = (unit == r) & (np.arange(len(unit)) != i)
                d[r] = np.linalg.norm(F[i] - F[mask].mean(0))
            hits.append(min(d, key=d.get))
        cnt = pd.Series(hits).value_counts()
        share = cnt / len(hits)
        top = ", ".join(f"{k} {v:.0%}" for k, v in share.head(3).items())

        # Null: how often does the top share reach this level when the
        # reference labels are shuffled among the reference chunks?  This asks
        # whether the winner is winning by more than the reference sizes and
        # the geometry of the space would give it anyway.
        ridx = np.where(np.isin(unit, have))[0]
        rlab = unit[ridx]
        top_obs = float(share.iloc[0])
        null = []
        for _ in range(200):
            perm = rng.permutation(rlab)
            cs = {r: F[ridx[perm == r]].mean(0) for r in have}
            hh = [min(cs, key=lambda r: np.linalg.norm(F[i] - cs[r]))
                  for i in np.where(m)[0]]
            null.append(pd.Series(hh).value_counts(normalize=True).iloc[0])
        pv = float(np.mean(np.array(null) >= top_obs))
        print(f"  {q:<12}{int(m.sum()):>4}  {top:<52}p={pv:.3f}")
        out[q] = dict(n=int(m.sum()),
                      shares={k: float(v) for k, v in share.items()},
                      top=str(share.index[0]), top_share=top_obs, perm_p=pv,
                      d_source=float(share.get("D_source", 0.0)),
                      d_frame=float(share.get("D_Frame", 0.0)),
                      chance=1.0 / len(have))
    return out, D, F, unit, have


if __name__ == "__main__":
    # All three frames must be in the same feature space or the intersection
    # silently empties and every distance comes out zero, which reads as a
    # perfect result rather than as no result at all.  Guard on it.
    dtr = pd.read_csv("/home/claude/dtr_big_500.csv")
    tgt = pd.read_csv("/home/claude/target_chunks_500.csv")
    big = pd.read_csv("/home/claude/big_features_500_v2.csv")
    shared = set(dtr.columns) & set(tgt.columns) & set(big.columns)
    if len(shared) < 100:
        raise SystemExit(f"only {len(shared)} shared columns; wrong matrices")
    keep = sorted(shared)
    frames = [f[keep] for f in (dtr, tgt, big)]
    print("\n=== A. schools, mixed literary form ===")
    res, D, F, unit, have = affinity(frames)
    print(f"  {len(have)} references: {', '.join(have)}")
    print(f"  chance share for any one reference: {1/len(have):.1%}")

    print("\n=== B. Deuteronomy split into frame and code ===")
    res2, _, _, _, have2 = affinity(frames, refs=REFS_FORM)
    print(f"  {len(have2)} references: {', '.join(have2)}")

    json.dump(dict(refs=have, results=res, refs_form=have2, results_form=res2),
              open(os.path.join(RES, "dtr_affinity.json"), "w"), indent=1)
    print("\n  wrote results/dtr_affinity.json")
