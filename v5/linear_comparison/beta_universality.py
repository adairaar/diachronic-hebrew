"""
Does one date direction serve every register?  The linear arm of the question.

This check has been run on HBayes across six specifications and reported in
Fig. 2b: a model that fits a single beta across the pooled Greek registers
orders texts *inside* a register at mean Spearman rho between -0.44 and +0.19,
against 0.401 for a fit made inside the group.  The direction estimated across
registers does not transfer into them.

If that were a property of the hierarchical model rather than of the corpus, the
paper's use of it would be unsafe, so it has to be asked of the plain estimator
too.  The linear version is direct: fit ridge on all 63 texts at once, score the
held-out estimates within each register, and compare against ridge fitted inside
each register separately.  Two quantities are reported.

  ordering   within-register Spearman of held-out estimates, pooled fit against
             per-register fit.  This is the same comparison Fig. 2b draws.
  direction  cosine between the pooled beta and each register's own beta.  A
             pooled direction that transfers should point roughly where the
             register's own direction points; one that does not is being pulled
             by the between-register contrast instead.

The cosine is computed on directions fitted to *all* texts in each set rather
than held out, because it is a statement about what the estimator learns, not a
prediction to be validated.
"""
import os
import json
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


DATA = _load("data")
REF = _load("reference_loto")

LAMS = np.logspace(-1, 6, 15)
MIN_N = 4          # a Spearman on three points is not a measurement


def ridge_beta(M, y, lams=LAMS):
    """Primal coefficient vector, penalty chosen by exact LOO on the fit set."""
    A = M - M.mean(0)
    b = y - y.mean()
    K = A @ A.T
    best, best_err = None, np.inf
    for lam in lams:
        Ki = np.linalg.inv(K + lam * np.eye(len(y)))
        a = Ki @ b
        err = np.abs(a / np.diag(Ki)).mean()
        if err < best_err:
            best_err, best = err, lam
    a = np.linalg.solve(K + best * np.eye(len(y)), b)
    return A.T @ a, best


def main():
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    M, _ = REF.text_means(d)
    y = d["prior_mu"].astype(float)
    reg = np.array([str(x) for x in d["register"]])

    # one fit over everything, scored inside each register
    pooled = REF.ridge_loto(M, y)
    b_pool, lam_pool = ridge_beta(M, y)

    rows = {}
    for r in sorted(set(reg)):
        m = reg == r
        if m.sum() < MIN_N:
            continue
        rho_pool = spearmanr(pooled[m], y[m]).statistic
        own = REF.ridge_loto(M[m], y[m])
        rho_own = spearmanr(own, y[m]).statistic
        b_own, _ = ridge_beta(M[m], y[m])
        cos = float(b_pool @ b_own /
                    (np.linalg.norm(b_pool) * np.linalg.norm(b_own)))
        rows[r] = dict(n=int(m.sum()), rho_pooled_fit=float(rho_pool),
                       rho_own_fit=float(rho_own), cosine=cos)

    print("\n  a single date direction fitted across registers, scored inside "
          "each\n")
    print(f"  {'register':<16}{'n':>4}{'pooled fit':>12}{'own fit':>10}"
          f"{'cos(beta)':>11}")
    for r, v in rows.items():
        print(f"  {r:<16}{v['n']:>4}{v['rho_pooled_fit']:>12.3f}"
              f"{v['rho_own_fit']:>10.3f}{v['cosine']:>11.3f}")

    mp = float(np.mean([v["rho_pooled_fit"] for v in rows.values()]))
    mo = float(np.mean([v["rho_own_fit"] for v in rows.values()]))
    mc = float(np.mean([v["cosine"] for v in rows.values()]))
    print(f"\n  {'mean':<16}{'':>4}{mp:>12.3f}{mo:>10.3f}{mc:>11.3f}")
    print(f"\n  pooled-fit ordering is {mo - mp:+.3f} worse than a fit made "
          f"inside the group.")
    print(f"  mean cosine between the pooled direction and a register's own "
          f"direction: {mc:.3f}")

    out = dict(registers=rows, mean_rho_pooled=mp, mean_rho_own=mo,
               mean_cosine=mc, lambda_pooled=float(lam_pool),
               note="linear arm of the beta-universality check; HBayes "
                    "version is in Fig. 2b")
    dst = os.path.join(H, "results", "beta_universality_linear.json")
    json.dump(out, open(dst, "w"), indent=1)
    print(f"\n  wrote {dst}")


if __name__ == "__main__":
    main()
