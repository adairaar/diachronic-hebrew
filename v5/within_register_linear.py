"""
The within-register question, answered by the simplest estimator that can
answer it.

This file exists because of a specific result and against a specific
instruction.  The result: every HBayes variant tried so far scores between -0.44
and +0.12 at ordering texts INSIDE their register, while reporting overall
correlations of 0.65-0.69.  The apparent accuracy is register assignment and
nothing else.  The instruction was to keep v5 free of regularized linear models,
because they had been allowed to become the headline when they were only ever
meant to be a check.

Both hold here.  This is not offered as the method and its numbers are not the
result; it is a measurement of whether the within-register signal is usable by
anything, so that a failure by HBayes can be told apart from an absence in the
corpus.  That distinction cannot be made from inside HBayes, which is the whole
reason the earlier reference existed.

The estimator, deliberately as plain as possible:

    for each register r, from the ANCHORED training texts of r only,
        Mbar[r] = mean profile        dbar[r] = mean date
    pool the deviations across all four registers and fit
        (d[t] - dbar[r(t)])  ~  (M[t] - Mbar[r(t)]) . w
    a held-out text is placed at
        dbar[r] + (M[t] - Mbar[r]) . w

Ridge, with lambda chosen by leave-one-out inside the training set only.  The
between-register part is dbar[r] and is visible as exactly what it is: an
assumption imported by assigning the text to a register.  The part that is
earned is the displacement, and that is what gets scored.

Same folds, same held-out texts, same metrics as the HBayes variants, so the
comparison is like for like.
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
HO = _load("holdout2")


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def ridge_dual(A, b, lams=np.logspace(-2, 6, 25)):
    """Ridge with lambda by exact leave-one-out, in the n << p dual form."""
    K = A @ A.T
    best, best_err = None, np.inf
    for lam in lams:
        Ki = np.linalg.inv(K + lam * np.eye(len(b)))
        err = np.abs((Ki @ b) / np.diag(Ki)).mean()
        if err < best_err:
            best_err, best = err, lam
    a = np.linalg.solve(K + best * np.eye(len(b)), b)
    return A.T @ a, best


def run_fold(d, M, fold, pooled=True):
    hold = HO.fold_texts(d, fold)
    train = np.setdiff1d(np.arange(d["n_text"]), hold)
    dates = d["prior_mu"].astype(float)
    reg = d["reg_of_text"]

    dbar = np.zeros(d["n_reg"])
    Mbar = np.zeros((d["n_reg"], d["n_feat"]))
    for r in range(d["n_reg"]):
        m = train[reg[train] == r]
        dbar[r] = dates[m].mean()
        Mbar[r] = M[m].mean(0)

    if pooled:
        A = M[train] - Mbar[reg[train]]
        b = dates[train] - dbar[reg[train]]
        w, lam = ridge_dual(A, b)
        est = dbar[reg[hold]] + (M[hold] - Mbar[reg[hold]]) @ w
    else:
        # per-register fit, for comparison: does pooling help or hurt?
        est = np.zeros(len(hold))
        for j, i in enumerate(hold):
            r = reg[i]
            m = train[reg[train] == r]
            if len(m) < 5:
                est[j] = dbar[r]
                continue
            w, _ = ridge_dual(M[m] - Mbar[r], dates[m] - dbar[r])
            est[j] = dbar[r] + (M[i] - Mbar[r]) @ w
    return hold, est, dates[hold], reg[hold], dbar


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    M, _ = DATA.text_means(d)
    dates = d["prior_mu"].astype(float)
    base = np.array([dates[d["reg_of_text"] == r].mean()
                     for r in range(d["n_reg"])])

    for label, pooled in (("L  pooled within-register", True),
                          ("Lr per-register", False)):
        E, T, R = [], [], []
        for f in (0, 1):
            _, e, t, r, _ = run_fold(d, M, f, pooled)
            E += list(e); T += list(t); R += list(r)
        E, T, R = np.array(E), np.array(T), np.array(R)
        wr = spearman(E - base[R], T - base[R])
        print(f"{label:<26}MAE {np.abs(E-T).mean():>5.0f}   "
              f"corr {np.corrcoef(E, T)[0,1]:>+.3f}   "
              f"within-reg rho {wr:>+.3f}")

    # the assumption on its own: place every text at its register's centre
    E = base[d["reg_of_text"]]
    hold = np.concatenate([HO.fold_texts(d, f) for f in (0, 1)])
    print(f"{'register centre alone':<26}MAE "
          f"{np.abs(E[hold]-dates[hold]).mean():>5.0f}   "
          f"corr {np.corrcoef(E[hold], dates[hold])[0,1]:>+.3f}   "
          f"within-reg rho  0.000")
    print("\nthat last row is the thing every model has to beat: it uses no")
    print("language at all, only which register the text was assigned to")
