"""
Gate test: is the authorship signal strong enough to attribute texts, or only
strong enough to be detected?

Those are very different claims.  We measured same-author residual congruence at
phi 0.327 against 0.022 for random pairs, p < 0.0002 -- that says the signal
exists.  Attribution needs more: for a given text, its true sibling has to be
the NEAREST of the other sixty-two, not merely closer than average.  A signal
can be highly significant and still useless for identification, and the
difference decides whether source criticism is approachable this way.

Two gates, one per corpus.

Greek.  Eleven author pairs, and in every case the two works differ in subject
-- Aristotle's Ethics against his Politics, Xenophon's Anabasis against his
Hellenica.  So a sibling found at rank 1 is not topic matching.  Reported as
top-1 accuracy and the rank distribution, against the chance rank of 31.

Hebrew.  Four Late Biblical Hebrew narrative books by different hands, close in
date -- Chronicles 330, Ezra 380, Nehemiah 380, Esther 300.  Same register, same
genre, same era, so nothing but authorship distinguishes them chronologically.
Chunks are classified by book under leave-one-chunk-out.  The confound here is
topic rather than time, and it is why this is a gate and not a result: Esther is
a court tale and Chronicles is genealogy and regnal record, so high accuracy
could be subject matter.  The informative comparison is Ezra against Nehemiah,
which share subject, setting and period, and were transmitted as one book.
"""
import os
import json
import importlib.util as ilu
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(H, "results")


def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data")
HD = _load("hebrew_data")
WRL = _load("within_register_linear")


def greek_gate():
    S = np.load(os.path.join(RES, "resid_tucker.npy"))
    meta = json.load(open(os.path.join(RES, "residual_structure.json")))
    texts, authors = meta["texts"], np.array(meta["authors"])
    n = len(texts)
    np.fill_diagonal(S, -np.inf)

    rows = []
    for i in range(n):
        sibs = np.where((authors == authors[i]) & (np.arange(n) != i))[0]
        if len(sibs) == 0:
            continue
        order = np.argsort(-S[i])
        rank = min(int(np.where(order == s)[0][0]) + 1 for s in sibs)
        rows.append((texts[i], authors[i], rank))

    ranks = np.array([r[2] for r in rows])
    print(f"Greek: {len(rows)} texts with a sibling in the corpus")
    print(f"  top-1 accuracy      {np.mean(ranks == 1):.2f}   "
          f"(chance {1/(len(texts)-1):.3f})")
    print(f"  top-3               {np.mean(ranks <= 3):.2f}")
    print(f"  median sibling rank {np.median(ranks):.0f}   "
          f"(chance median {len(texts)//2})")
    print(f"\n  {'text':<30}{'author':<24}{'sibling rank':>13}")
    for t, a, r in sorted(rows, key=lambda x: x[2]):
        print(f"  {t[:29]:<30}{a[:23]:<24}{r:>13}")
    return dict(top1=float(np.mean(ranks == 1)),
                top3=float(np.mean(ranks <= 3)),
                median_rank=float(np.median(ranks)))


def hebrew_gate():
    import pandas as pd
    B = pd.read_csv(os.path.join(os.path.dirname(H), "big_features_500.csv"))
    B["book"] = B.unit.str.replace(r"_c\d+$", "", regex=True)
    keep = ["Chronicles", "Ezra", "Nehemiah", "Esther"]
    B = B[B.book.isin(keep)].copy()
    meta = {"chunk_id", "unit", "date_bce", "genre", "register", "n_words",
            "sigma", "book"}
    feats = [c for c in B.columns if c not in meta]
    X = B[feats].astype(float)
    good = (X.std() > 0) & (X.isna().mean() < 0.2)
    X = X.loc[:, good.values]
    X = ((X - X.mean()) / X.std()).fillna(0.0).values
    lab = B.book.values

    print(f"\nHebrew: {len(X)} chunks from {len(keep)} LBH narrative books")
    for b in keep:
        print(f"  {b:<14}{int((lab == b).sum()):>4} chunks")

    def loo_acc(mask, labels):
        Xs, ys = X[mask], labels[mask]
        cls = sorted(set(ys))
        hit = 0
        for i in range(len(Xs)):
            tr = np.setdiff1d(np.arange(len(Xs)), [i])
            cents, ok = [], []
            for c in cls:
                m = tr[ys[tr] == c]
                if len(m):
                    cents.append(Xs[m].mean(0)); ok.append(c)
            dist = [np.linalg.norm(Xs[i] - c) for c in cents]
            hit += ok[int(np.argmin(dist))] == ys[i]
        return hit / len(Xs), len(Xs), max(
            (ys == c).mean() for c in cls)

    a, n, maj = loo_acc(np.ones(len(X), bool), lab)
    print(f"\n  all four books      accuracy {a:.2f}   "
          f"majority baseline {maj:.2f}   n={n}")
    m = np.isin(lab, ["Ezra", "Nehemiah"])
    a2, n2, maj2 = loo_acc(m, lab)
    print(f"  Ezra vs Nehemiah    accuracy {a2:.2f}   "
          f"majority baseline {maj2:.2f}   n={n2}")
    print("  Ezra and Nehemiah share subject, setting and period and were")
    print("  transmitted as one book, so this pair is the one that tests")
    print("  authorship rather than topic.")
    return dict(all_four=float(a), ezra_neh=float(a2),
                ezra_neh_baseline=float(maj2))


if __name__ == "__main__":
    g = greek_gate()
    h = hebrew_gate()
    json.dump(dict(greek=g, hebrew=h),
              open(os.path.join(RES, "attribution_gate.json"), "w"), indent=1)
