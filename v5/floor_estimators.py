"""
Is the detectability floor a property of the corpus or of the estimator?

The paper's central number is a bound: the smallest per-century shift this
corpus would reveal.  It is measured by injecting a signal of known amplitude
and asking whether a leave-one-book-out fit can then order the books, and it has
so far been measured with one estimator.  That leaves an objection open, and it
is the strongest objection available: perhaps Hebrew's floor of 1.75 says
nothing about Hebrew and everything about the penalized linear estimator, and a
better method would see the 0.59 that is actually there.

The objection cannot be answered by defending the estimator.  It can be answered
by removing it -- running the identical injection sweep through several
unrelated estimator families and seeing whether the floor moves.  If methods
with different inductive biases agree, the floor belongs to the corpus.  If one
of them sees a much smaller signal, the paper's bound is wrong and we would
rather know now.

The five here span the reasonable choices for n around 18 and p around 600:

  ridge      the published estimator, L2 with the penalty chosen by exact
             leave-one-out inside the training set
  pls        partial least squares, which builds components to covary with the
             target rather than to explain the features
  pcr        principal-component regression, whose components are chosen
             without reference to the target at all
  knn        nearest neighbours on the correlation metric, which assumes only
             that texts near in feature space are near in date, and imposes no
             linear structure whatever
  weighted   a correlation-weighted composite: score each feature by its own
             within-training correlation with date and take a weighted sum.
             This is close to what a philologist does by hand with a shortlist,
             and it is the one method here with no multivariate fitting at all.

Detection is Spearman on held-out estimates throughout, as in detectability.py,
so the comparison is of ordering ability and none of these methods is penalized
for being poorly calibrated.  A floor is the smallest injected amplitude
detected in at least 80% of repetitions against each method's own permutation
threshold -- each estimator is judged against its own null, never against
another's.
"""
import os
import json
import sys
import importlib.util as ilu

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
AMPS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
REPS = 40
SEED = 0


def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA, HD = _load("data"), _load("hebrew_data")
DET = _load("detectability")
spearman = DET.spearman


# ---------------------------------------------------------------- estimators
def _center(Mtr, ytr):
    return Mtr.mean(0), ytr.mean()


def est_ridge(Mtr, ytr, Mte, lams=np.logspace(-1, 6, 15)):
    xm, ym = _center(Mtr, ytr)
    A, b = Mtr - xm, ytr - ym
    K = A @ A.T
    best, err_best = None, np.inf
    for lam in lams:
        Ki = np.linalg.inv(K + lam * np.eye(len(b)))
        a = Ki @ b
        err = np.abs(a / np.diag(Ki)).mean()
        if err < err_best:
            err_best, best = err, lam
    a = np.linalg.solve(K + best * np.eye(len(b)), b)
    return ym + ((Mte - xm) @ A.T) @ a


def est_pls(Mtr, ytr, Mte, n_comp=2):
    from sklearn.cross_decomposition import PLSRegression
    xm, ym = _center(Mtr, ytr)
    k = min(n_comp, max(1, len(ytr) - 2))
    m = PLSRegression(n_components=k, scale=False)
    m.fit(Mtr - xm, ytr - ym)
    return ym + m.predict(Mte - xm).ravel()


def est_pcr(Mtr, ytr, Mte, n_comp=3):
    xm, ym = _center(Mtr, ytr)
    A = Mtr - xm
    k = min(n_comp, max(1, min(A.shape) - 1))
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    V = Vt[:k].T
    Z = A @ V
    coef = np.linalg.lstsq(Z, ytr - ym, rcond=None)[0]
    return ym + ((Mte - xm) @ V) @ coef


def est_knn(Mtr, ytr, Mte, k=3):
    # correlation distance, so overall magnitude differences between passages
    # do not drive the neighbour choice
    def norm(X):
        Xc = X - X.mean(1, keepdims=True)
        return Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12)
    A, B = norm(Mtr), norm(Mte)
    sim = B @ A.T
    kk = min(k, len(ytr))
    idx = np.argsort(-sim, axis=1)[:, :kk]
    return ytr[idx].mean(1)


def est_weighted(Mtr, ytr, Mte):
    """Score each feature by its own correlation with date; weighted sum."""
    xm, ym = _center(Mtr, ytr)
    A = Mtr - xm
    yc = ytr - ym
    sd = A.std(0) + 1e-12
    r = (A / sd).T @ yc / (len(yc) * yc.std() + 1e-12)
    w = r / (np.abs(r).sum() + 1e-12)
    zs_tr = (A / sd) @ w
    zs_te = ((Mte - xm) / sd) @ w
    # map the composite onto the date scale with a single OLS slope
    s = np.polyfit(zs_tr, yc, 1)
    return ym + np.polyval(s, zs_te)


ESTIMATORS = {"ridge": est_ridge, "pls": est_pls, "pcr": est_pcr,
              "knn": est_knn, "weighted": est_weighted}


def loo_rho(M, y, est):
    pred = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.setdiff1d(np.arange(len(y)), [i])
        pred[i] = np.asarray(est(M[tr], y[tr], M[i:i + 1])).ravel()[0]
    return spearman(pred, y)


def sweep(M, y, est, rng, amps=AMPS, reps=REPS):
    out = {}
    for a in amps:
        rhos = []
        for _ in range(reps):
            ys = rng.permutation(y)              # kill the real chronology
            b = rng.normal(size=M.shape[1])
            b /= np.linalg.norm(b)
            rhos.append(loo_rho(M + a * np.outer(ys / 100.0, b), ys, est))
        out[a] = np.array(rhos)
    thr = float(np.percentile(out[0.0], 95))
    floor = None
    for a in amps:
        if a > 0 and (out[a] > thr).mean() >= 0.8:
            floor = a
            break
    return out, thr, floor


def corpus(which):
    if which == "greek":
        d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                            os.path.join(H, "data", "greek_manifest.json"))
        # text means computed here rather than imported, so this file does not
        # depend on the linear_comparison tree it is meant to be independent of
        n_t, n_f = d["n_text"], d["n_feat"]
        M = np.zeros((n_t, n_f)); cnt = np.zeros(n_t)
        np.add.at(M, d["text_idx"], d["feat"])
        np.add.at(cnt, d["text_idx"], 1.0)
        M = M / cnt[:, None]
        y = d["prior_mu"].astype(float)
        g = np.array([str(x) for x in d["genre_of_text"]])
        m = g == "prose_history"
        return M[m], y[m]
    d = HD.load_hebrew(genres=("prophecy",), extra_units=())
    n_t, n_f = d["n_text"], d["n_feat"]
    M = np.zeros((n_t, n_f)); cnt = np.zeros(n_t)
    np.add.at(M, d["text_idx"], d["feat"])
    np.add.at(cnt, d["text_idx"], 1.0)
    return M / cnt[:, None], d["prior_mu"].astype(float)


def main(which):
    M, y = corpus(which)
    print(f"\n  {which}: {M.shape[0]} texts, {M.shape[1]} features, "
          f"span {y.max() - y.min():.0f} years\n")
    print(f"  {'estimator':<12}{'null 95th':>11}{'floor':>8}"
          + "".join(f"{f'A={a}':>8}" for a in (1.0, 1.5, 2.0, 3.0)))
    res = {}
    for name, est in ESTIMATORS.items():
        rng = np.random.default_rng(SEED)       # same injections for each
        out, thr, floor = sweep(M, y, est, rng)
        det = {a: float((out[a] > thr).mean()) for a in out}
        res[name] = dict(threshold=thr, floor=floor,
                         detection={str(k): v for k, v in det.items()})
        f = f"{floor:.2f}" if floor else ">3.0"
        print(f"  {name:<12}{thr:>11.3f}{f:>8}"
              + "".join(f"{det[a]:>8.0%}" for a in (1.0, 1.5, 2.0, 3.0)),
              flush=True)

    floors = [v["floor"] for v in res.values() if v["floor"]]
    if floors:
        print(f"\n  floors: {min(floors):.2f} to {max(floors):.2f} "
              f"across {len(res)} estimator families")
    dst = os.path.join(H, "results", f"floor_estimators_{which}.json")
    json.dump(res, open(dst, "w"), indent=1)
    print(f"  wrote {dst}\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "hebrew")
