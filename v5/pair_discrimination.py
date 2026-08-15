"""
Can these features tell two Hebrew books apart?

This exists because a table of pairwise discrimination accuracies appeared in
the draft with no script behind it.  Rather than delete the claim or trust a
number whose provenance had been lost, the measurement is redone here from the
feature file, under the protocol attribution_gate.py already uses for the four
LBH narrative books: nearest centroid, leave-one-chunk-out, scored against the
majority-class baseline.

The pairs are chosen to make the result mean something, and the two that matter
most are the ones expected to FAIL.

  Isaiah 40-55 vs Ezekiel        thirty-five years apart, same genre.  If a
                                 pair this close in date separates, the
                                 features are reading something other than
                                 date.
  Jeremiah oracles vs Ezekiel    same era, both prophetic, both large.
  Isaiah 1-39 vs Isaiah 40-55    different authors on the standard view; a
                                 positive control for the composite-book case.
  Chronicles vs Nehemiah         same era, same register.
  Isaiah 1-39 vs Micah           contemporaries.  Expected at baseline.
  Ezra vs Nehemiah               same subject, same setting, transmitted as one
                                 book.  Expected at baseline, and the sharpest
                                 test of whether this is authorship or topic.

A pair sitting AT its majority baseline is not a failure of the measurement; it
is the measurement telling us the two books are not separable by these features,
which is the honest complement to the pairs that separate at 1.00.
"""
import os
import json
import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(H)
RES = os.path.join(H, "results")

META = {"chunk_id", "unit", "date_bce", "genre", "register", "n_words",
        "sigma", "book"}

PAIRS = [
    ("Isaiah_2", "Ezekiel", "35 years apart"),
    ("Jer_oracle", "Ezekiel", "same era"),
    ("Isaiah_1", "Isaiah_2", "different authors by consensus"),
    ("Chronicles", "Nehemiah", "same era"),
    ("Isaiah_1", "Micah", "contemporaries"),
    ("Ezra", "Nehemiah", "same topic"),
]

PRETTY = {"Isaiah_1": "Isaiah 1-39", "Isaiah_2": "Isaiah 40-55",
          "Isaiah_3": "Isaiah 56-66", "Jer_oracle": "Jeremiah oracles"}


def load():
    B = pd.read_csv(os.path.join(REPO, "big_features_500.csv"))
    B = B.copy()
    B["book"] = B.unit.str.replace(r"_c\d+$", "", regex=True)
    return B


def loo_nearest_centroid(X, y):
    """Leave-one-chunk-out nearest-centroid accuracy.

    Standardization is refit on the training part at every fold.  Doing it once
    over the whole pair would leak each held-out chunk into the scaling, which
    on samples this small is not a negligible amount of leakage.
    """
    cls = sorted(set(y))
    hit = 0
    for i in range(len(X)):
        tr = np.setdiff1d(np.arange(len(X)), [i])
        mu, sd = X[tr].mean(0), X[tr].std(0)
        ok = sd > 0
        Z = (X[:, ok] - mu[ok]) / sd[ok]
        cents = [Z[tr][y[tr] == c].mean(0) for c in cls]
        d = [np.linalg.norm(Z[i] - c) for c in cents]
        hit += (cls[int(np.argmin(d))] == y[i])
    return hit / len(X)


if __name__ == "__main__":
    B = load()
    feats = [c for c in B.columns if c not in META]

    print(f"  {'pair':<34}{'n':>4}{'accuracy':>10}{'baseline':>10}  note")
    rows = []
    for a, b, note in PAIRS:
        m = B.book.isin([a, b]).values
        if m.sum() == 0:
            print(f"  {a} vs {b}: no chunks")
            continue
        S = B[m]
        X = S[feats].astype(float)
        # a feature that is constant or mostly missing within THIS pair carries
        # nothing for THIS comparison, whatever it does elsewhere
        good = (X.std() > 0) & (X.isna().mean() < 0.2)
        X = X.loc[:, good.values].fillna(0.0).values
        y = S.book.values
        acc = loo_nearest_centroid(X, y)
        base = max((y == a).mean(), (y == b).mean())
        label = f"{PRETTY.get(a, a)} vs {PRETTY.get(b, b)}"
        flag = "  AT BASELINE" if acc <= base + 1e-9 else ""
        print(f"  {label:<34}{len(y):>4}{acc:>10.2f}{base:>10.2f}  {note}{flag}")
        rows.append(dict(a=a, b=b, n=int(len(y)), acc=float(acc),
                         baseline=float(base), note=note,
                         n_features=int(X.shape[1])))

    json.dump(rows, open(os.path.join(RES, "pair_discrimination.json"), "w"),
              indent=1)
    print(f"\n  wrote results/pair_discrimination.json")
