"""
Is HBayes worse than ridge, or is it being asked a harder question?

The two estimators have been compared on numbers that were never comparable.
Ridge is scored leave-one-TEXT-out: 62 texts anchored, one held out, repeated 63
times.  HBayes is scored by holdout2's seven folds: 54 anchored, nine held out
with their priors removed, repeated seven times.  Predicting a text with 54
neighbours anchored is a different task from predicting it with 62, and the
held-out nine are dated jointly rather than one at a time.

So the honest comparison runs ridge under HBayes's protocol.  Same folds, same
nine texts held out at a time, same scoring.  Whatever gap survives that is a
difference between the estimators; whatever disappears was a difference between
the questions.

Nothing here refits HBayes -- its fold estimates are read from disk -- so this
costs seconds and settles a claim the paper would otherwise have to hedge.
"""
import os
import json
import glob
import importlib.util as ilu

import numpy as np
from scipy.stats import spearmanr

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_here = os.path.dirname(os.path.abspath(__file__))


def _load(n):
    base = _here if os.path.exists(os.path.join(_here, n + ".py")) else H
    s = ilu.spec_from_file_location(n, os.path.join(base, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA, REF, HO = _load("data"), _load("reference_loto"), _load("holdout2")
LAMS = np.logspace(-1, 6, 15)


def ridge_predict(Mtr, ytr, Mte, lams=LAMS):
    """Fit on the training texts, predict the held-out block.

    Penalty chosen by exact leave-one-out inside the training set only, so no
    held-out text influences the penalty that predicts it.
    """
    A = Mtr - Mtr.mean(0)
    ym = ytr.mean()
    b = ytr - ym
    K = A @ A.T
    best, err_best = None, np.inf
    for lam in lams:
        Ki = np.linalg.inv(K + lam * np.eye(len(ytr)))
        a = Ki @ b
        err = np.abs(a / np.diag(Ki)).mean()
        if err < err_best:
            err_best, best = err, lam
    a = np.linalg.solve(K + best * np.eye(len(ytr)), b)
    return ym + ((Mte - Mtr.mean(0)) @ A.T) @ a


def score(name, y, e):
    mae = float(np.abs(e - y).mean())
    base = float(np.abs(y - y.mean()).mean())
    pear = float(np.corrcoef(e, y)[0, 1])
    spear = float(spearmanr(e, y).statistic)
    print(f"  {name:<34}{len(y):>4}{mae:>8.0f}{base:>10.0f}"
          f"{pear:>9.3f}{spear:>10.3f}")
    return dict(n=len(y), mae=mae, baseline=base, pearson=pear, spearman=spear)


def main():
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    M, _ = REF.text_means(d)
    y = d["prior_mu"].astype(float)
    n = len(y)

    print(f"\n  {'protocol':<34}{'n':>4}{'MAE':>8}{'baseline':>10}"
          f"{'pearson':>9}{'spearman':>10}")

    # 1. ridge as the paper reports it
    out = {}
    out["ridge_loto"] = score("ridge, leave-one-text-out",
                              y, REF.ridge_loto(M, y))

    # 2. ridge under HBayes's folds
    est = np.full(n, np.nan)
    for k in range(HO.FOLDS):
        hold = HO.fold_texts(d, k)
        tr = np.setdiff1d(np.arange(n), hold)
        est[hold] = ridge_predict(M[tr], y[tr], M[hold])
    out["ridge_folds"] = score("ridge, HBayes's 7 folds", y, est)

    # 3. HBayes on those same folds, read from disk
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
        out["hbayes_folds"] = score("HBayes, same 7 folds (24k steps)",
                                    y[m], hb[m])

        # like-for-like on exactly the texts HBayes managed
        out["ridge_folds_same_texts"] = score(
            "ridge, same folds, same texts", y[m], est[m])

    print()
    if "hbayes_folds" in out:
        g_proto = out["ridge_loto"]["mae"] - out["ridge_folds"]["mae"]
        g_model = out["hbayes_folds"]["mae"] - out["ridge_folds_same_texts"]["mae"]
        print(f"  MAE cost of the harder protocol, ridge to ridge: "
              f"{-g_proto:+.0f} yr")
        print(f"  MAE gap between estimators at matched protocol:  "
              f"{g_model:+.0f} yr")
        print("\n  The first number is what the protocol costs; the second is")
        print("  what the model choice costs.  Only the second is a claim")
        print("  about HBayes.")

    dst = os.path.join(H, "results", "matched_protocol.json")
    json.dump(out, open(dst, "w"), indent=1)
    print(f"\n  wrote {dst}\n")


if __name__ == "__main__":
    main()
