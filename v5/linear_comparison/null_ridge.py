"""
Acceptance criterion (a), run first on the reference rather than on HBayes.

The structural null is the test that killed v4: permute the anchor dates among
texts, refit end to end, and re-estimate the held-out texts.  If estimates made
from scrambled anchors are as good as estimates made from real ones, the method
is reading structure -- genre composition, corpus shape, where the data is dense
-- and not chronology.  v4 ran this on the ordering of anchors, where it passed,
and never on the estimates, where it did not.

Running it on HBayes means a full 7-fold pass per permutation, which is about
seventy minutes; a decent null needs tens of those.  Running it on the ridge
takes under a second per permutation, and the ridge has been the honest
reference throughout: it is what caught the exponentiated scale, the unconverged
optimizer, and the calibration inversion.  If chronology survives permutation
here, the corpus has no chronological signal to find and no model will find it.
If it does not survive here, HBayes gets tested next, with a small number of
permutations, to confirm rather than to discover.

Two permutations are run, and the difference between them is the whole point.

  free          anchor dates shuffled among all texts.  Destroys both the
                language-to-date mapping and the genre-to-date association.
  within-genre  dates shuffled only among texts of the same genre.  Leaves each
                genre's date distribution exactly as it was, so a method that
                dates by genre membership scores as well as it did before.

Passing the free null and failing the within-genre null is the diagnosis "this
is genre, not chronology".  That is what has to be ruled out.
"""
import os
import json
import importlib.util as ilu
import numpy as np

# This file lives one level down from the analysis tree; sibling
# modules resolve against the parent, not against this directory.
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data")
REF = _load("reference_loto")
ARCH2 = _load("archaize2")
HO = _load("holdout2")


def kfold_pred(M, y_train_labels, folds):
    """Predict every text from a model trained on the other folds.

    y_train_labels is what the anchors say -- the real dates, or a permutation
    of them.  Predictions are always scored against the real dates.
    """
    pred = np.zeros(len(y_train_labels))
    for hold in folds:
        tr = np.setdiff1d(np.arange(len(y_train_labels)), hold)
        ym, xm, w = ARCH2.ridge_weights(M[tr], y_train_labels[tr])
        pred[hold] = ARCH2.apply_w(M[hold], ym, xm, w)
    return pred


def score(pred, truth):
    return (float(np.abs(pred - truth).mean()),
            float(np.corrcoef(pred, truth)[0, 1]))


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    M, _ = REF.text_means(d)
    y = d["prior_mu"].astype(float)
    g = np.array([str(x) for x in d["genre_of_text"]])
    folds = [HO.fold_texts(d, k) for k in range(HO.FOLDS)]

    real_mae, real_r = score(kfold_pred(M, y, folds), y)
    print(f"real anchors: MAE {real_mae:.0f} yr, corr {real_r:.3f}\n")

    rng = np.random.default_rng(0)
    N = 500
    out = {}
    for mode in ("free", "within-genre"):
        maes, rs = [], []
        for _ in range(N):
            yp = y.copy()
            if mode == "free":
                yp = rng.permutation(yp)
            else:
                for gg in np.unique(g):
                    m = g == gg
                    yp[m] = rng.permutation(yp[m])
            a, b = score(kfold_pred(M, yp, folds), y)
            maes.append(a)
            rs.append(b)
        maes, rs = np.array(maes), np.array(rs)
        p_mae = float((maes <= real_mae).mean())
        p_r = float((rs >= real_r).mean())
        out[mode] = dict(mae_median=float(np.median(maes)),
                         mae_p5=float(np.percentile(maes, 5)),
                         r_median=float(np.median(rs)),
                         r_p95=float(np.percentile(rs, 95)),
                         p_mae=p_mae, p_r=p_r)
        print(f"{mode} permutation, {N} draws")
        print(f"  MAE   median {np.median(maes):>5.0f}  5th pct "
              f"{np.percentile(maes,5):>5.0f}   P(null <= real) = {p_mae:.3f}")
        print(f"  corr  median {np.median(rs):>+5.3f}  95th pct "
              f"{np.percentile(rs,95):>+5.3f}   P(null >= real) = {p_r:.3f}\n")

    out["real"] = dict(mae=real_mae, corr=real_r)
    json.dump(out, open(os.path.join(H, "results", "null_ridge.json"), "w"),
              indent=1)
