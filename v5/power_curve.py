"""
The number of anchored texts required, with an interval instead of a guess.

Three earlier attempts at this number failed, each in its own way: a synthetic
corpus that reused source texts and made detection twice as easy; a generative
version that double-counted noise and made it harder; and a curve extrapolation
that gave 38, 0, 1155, 48 and 185 on five random seeds.  The quantity is a
nonlinear functional -- solve a fitted logistic for 80% -- and it is unstable
whenever the fitted slope approaches zero, which is exactly the regime Hebrew is
in.

Three changes.

  Binomial fitting.  Detection is measured as Bernoulli outcomes and fitted by
  logistic regression on those outcomes, not by least squares on the logits of
  the proportions.  The old way clipped proportions at 2% and 98% and weighted a
  point measured at 5% the same as one at 50%, which is backwards: the
  informative points for a slope are the ones near the middle, and Hebrew's are
  nearly all near the bottom.

  A real bootstrap.  Resampling captures two things at once -- which texts the
  corpus happens to contain, and the Monte Carlo noise of the simulation.  Texts
  are subsampled WITHOUT replacement, because drawing the same text twice
  recreates the matched-pair artifact that invalidated the first attempt.

  A slope borrowed from Greek, if it earns it.  The logistic slope in log(n) is
  how quickly power grows with sample size, which is a property of the estimator
  rather than of the language.  Greek measures it over a range where detection
  runs from 13% to 98%, so it is well determined there; Hebrew's own points sit
  between 3% and 46%, where it is not.  Fixing Hebrew's slope to Greek's leaves
  one parameter instead of two.  That is only legitimate if Greek's slope
  actually predicts Hebrew's observed points, so it is checked before use and
  discarded if it fails.

The expected outcome is a one-sided bound rather than an interval.  If the upper
end is undetermined, that is the answer: the corpus is short by an amount this
data cannot pin down, and saying so beats naming a number that moves by an order
of magnitude when the seed changes.

Runs one (corpus, size) cell per invocation and checkpoints, because this
environment kills long processes and a run that must restart from scratch is not
a run.
"""
import os
import sys
import json
import importlib.util as ilu
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(H, "results", "power")
os.makedirs(RES, exist_ok=True)


def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data")
HD = _load("hebrew_data")
DET = _load("detectability")

A_GREEK = 0.70
NULL_REPS = 40
SIG_REPS = 40


def corpus(which):
    if which == "greek":
        d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                            os.path.join(H, "data", "greek_manifest.json"))
        g = np.array([str(x) for x in d["genre_of_text"]])
        sel = np.where(g == "prose_history")[0]
    else:
        d = HD.load_hebrew(genres=("prophecy", "apocalyptic"), extra_units=())
        sel = np.where(~np.isnan(d["prior_mu"]))[0]
    M, _ = DATA.text_means(d)
    return M, d["prior_mu"].astype(float), sel, M.shape[1]


def trials(M, y, sel, n, n_sub, rng, nf):
    """Bernoulli detection outcomes at size n, over n_sub subsamples."""
    out = []
    for _ in range(n_sub):
        idx = rng.choice(sel, n, replace=False)
        nl = [DET.loo_rho(M[idx], rng.permutation(y[idx]))
              for _ in range(NULL_REPS)]
        thr = np.percentile(nl, 95)
        for _ in range(SIG_REPS):
            ys = rng.permutation(y[idx])
            b = rng.normal(size=nf)
            b /= np.linalg.norm(b)
            out.append(int(DET.loo_rho(
                M[idx] + A_GREEK * np.outer(ys / 100.0, b), ys) > thr))
    return out


def glm(x, yb, fixed_slope=None, iters=60):
    """Logistic regression by IRLS.  x is log(n), yb the Bernoulli outcomes."""
    x = np.asarray(x, float)
    yb = np.asarray(yb, float)
    if fixed_slope is not None:
        off = fixed_slope * x
        a = 0.0
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(a + off)))
            w = np.clip(p * (1 - p), 1e-6, None)
            a += ((yb - p).sum()) / w.sum()
        return a, fixed_slope
    beta = np.zeros(2)
    X = np.column_stack([np.ones_like(x), x])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ beta)))
        w = np.clip(p * (1 - p), 1e-6, None)
        z = X @ beta + (yb - p) / w
        WX = X * w[:, None]
        beta = np.linalg.solve(X.T @ WX + 1e-8 * np.eye(2), WX.T @ z)
    return float(beta[0]), float(beta[1])


def need(a, b, target=0.8):
    if b <= 1e-6:
        return np.inf
    return float(np.exp((np.log(target / (1 - target)) - a) / b))


if __name__ == "__main__":
    which, n = sys.argv[1], int(sys.argv[2])
    n_sub = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    path = os.path.join(RES, f"{which}_n{n}.json")
    if os.path.exists(path):
        print(f"{which} n={n} already done")
        raise SystemExit
    M, y, sel, nf = corpus(which)
    if n > len(sel):
        print(f"n={n} exceeds corpus ({len(sel)})")
        raise SystemExit
    rng = np.random.default_rng(1000 + n)
    o = trials(M, y, sel, n, n_sub, rng, nf)
    json.dump(dict(n=n, outcomes=o, rate=float(np.mean(o))), open(path, "w"))
    print(f"{which} n={n}: {np.mean(o):.1%} over {len(o)} trials", flush=True)
