"""
How badly does each estimator collapse toward the middle?

MAE and correlation are the wrong instruments for this question, and rewarding
them is how an estimator that hugs the corpus mean comes to look good.  A rule
that ignores the language entirely and returns the mean date scores a perfect
zero on bias and a respectable MAE; it is also useless.  Ridge was set aside
once in this project for exactly that reason -- its estimates pooled toward the
middle and said little about texts near the ends of the range -- and a
comparison that does not test for it will keep reaching the wrong verdict.

Three diagnostics, none of which a mean-hugging estimator can pass:

  slope        regression of estimate on truth.  1.0 is calibrated; 0.0 is the
               corpus mean returned regardless of input.  This is the direct
               measure of compression and the one that matters most.
  range ratio  spread of the estimates over spread of the truth, by inter-decile
               range.  Slope can be flattered by a few outliers; this cannot.
  edge error   signed error for the earliest and latest fifths of the corpus.  A
               collapsing estimator dates early texts late and late texts early,
               so these two numbers have opposite signs and large magnitude.
               This is the failure in the form a reader actually meets it.

Reported for the penalized linear estimator and for HBayes on the same folds, so
neither is credited for an easier task.
"""
import os
import json
import glob
import importlib.util as ilu

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
LC = os.path.join(H, "linear_comparison")


def _load(n, where=None):
    base = where or (LC if os.path.exists(os.path.join(LC, n + ".py")) else H)
    s = ilu.spec_from_file_location(n, os.path.join(base, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data", H)
REF = _load("reference_loto", LC)
HO = _load("holdout2", H)
MP = _load("matched_protocol", LC)


def diagnose(name, y, e):
    slope, intercept = np.polyfit(y, e, 1)
    q = np.percentile
    rng_ratio = (q(e, 90) - q(e, 10)) / (q(y, 90) - q(y, 10))
    lo = y <= q(y, 20)
    hi = y >= q(y, 80)
    err_lo = float((e[lo] - y[lo]).mean())
    err_hi = float((e[hi] - y[hi]).mean())
    print(f"  {name:<32}{slope:>8.2f}{rng_ratio:>10.2f}"
          f"{err_lo:>+11.0f}{err_hi:>+11.0f}")
    return dict(slope=float(slope), intercept=float(intercept),
                range_ratio=float(rng_ratio),
                mean_err_earliest_fifth=err_lo,
                mean_err_latest_fifth=err_hi,
                n=int(len(y)))


def main():
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    M, _ = REF.text_means(d)
    y = d["prior_mu"].astype(float)
    n = len(y)

    print("\n  slope 1.00 is calibrated; 0.00 returns the corpus mean.")
    print("  edge errors are signed: a collapsing estimator dates the")
    print("  earliest texts late (+) and the latest texts early (-).\n")
    print(f"  {'estimator':<32}{'slope':>8}{'range':>10}"
          f"{'early err':>11}{'late err':>11}")

    out = {}
    out["ridge_loto"] = diagnose("ridge, leave-one-text-out",
                                 y, REF.ridge_loto(M, y))

    est = np.full(n, np.nan)
    for k in range(HO.FOLDS):
        hold = HO.fold_texts(d, k)
        tr = np.setdiff1d(np.arange(n), hold)
        est[hold] = MP.ridge_predict(M[tr], y[tr], M[hold])
    out["ridge_folds"] = diagnose("ridge, 7 folds", y, est)

    rows = []
    for p in sorted(glob.glob(os.path.join(H, "results",
                                           "holdout2_k6_fold*.json"))):
        rows += json.load(open(p))
    if rows:
        idx = {str(t): i for i, t in enumerate(d["texts"])}
        hb = np.full(n, np.nan)
        for r in rows:
            hb[idx[str(r["text"])]] = float(r["est"])
        m = ~np.isnan(hb)
        out["hbayes_folds"] = diagnose("HBayes, 7 folds", y[m], hb[m])

    # the null estimator, for scale: no language at all
    out["corpus_mean"] = diagnose("corpus mean (no language)",
                                  y, np.full(n, y.mean()))

    print("\n  A slope near zero and edge errors of opposite sign are the")
    print("  same fact twice: the estimator is reporting where the corpus")
    print("  is, not where the text is.")

    dst = os.path.join(H, "results", "shrinkage.json")
    json.dump(out, open(dst, "w"), indent=1)
    print(f"\n  wrote {dst}\n")


if __name__ == "__main__":
    main()
