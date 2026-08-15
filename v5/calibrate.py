"""
Honest intervals, and what to do about the shrinkage.

Two problems are left over from the held-out run, and they are the two that
decide whether a date can be quoted at all.

The intervals are wrong.  The closed-form posterior SD has a median of 11 years
against a median error of 165 -- off by a factor of twelve -- because the
precision formula counts every passage in a text as an independent observation.
Passages from one book are nothing like independent.  That is the exact
pathology of the v2 output, where posteriors of plus or minus twenty years sat a
third of a standard deviation from the priors they were restating, and it is not
fixed by adjusting the model.  The fix is to stop deriving intervals from the
posterior and take them from the held-out errors, which are the only quantity
here that has actually been measured against known answers.  An interval built
from the empirical distribution of out-of-sample errors covers at its nominal
rate by construction, whatever the model believes about itself.

The estimates are shrunk.  est = 5 + 0.42*truth: a text is placed at its true
date only if that date is +9 CE, and everything else is pulled toward that
point.  This is ordinary regression shrinkage, not the density attraction that
sank v4 -- the Greek anchor density peaks at +123 while the attractor sits at
+9, near the anchor mean of -37 -- but it distorts dates just as effectively.
Undoing it, est_corrected = (est - a)/b, restores the scale at the cost of
multiplying the noise by 1/b.  Which of those is preferable is not a matter of
taste: for a claim of the form "this text is older than that one" the bias is
what matters and the variance is declared in the interval, so both versions are
computed and both are reported.

The correction is fitted out of fold.  Using all 63 texts to estimate a and b
and then correcting those same 63 would let each text contribute to its own
correction; the shrinkage line is refitted without each fold.
"""
import os
import json
import importlib.util as ilu
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))


def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data")
HO = _load("holdout2")


def deshrink(truth, est, fold):
    """(est - a)/b with (a, b) fitted on the other folds only."""
    out = np.zeros_like(est)
    for k in np.unique(fold):
        m = fold == k
        b, a = np.polyfit(truth[~m], est[~m], 1)
        out[m] = (est[m] - a) / b
    return out


def conformal(err, levels=(0.5, 0.8, 0.95)):
    """Half-widths from the empirical distribution of held-out errors.

    A +/- q interval where q is the L-th quantile of |error| covers L of the
    held-out texts by construction.  No distributional assumption, and no way
    for the model's own overconfidence to leak in.
    """
    a = np.abs(err)
    return {L: float(np.quantile(a, L)) for L in levels}


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    rows = HO.collect(6)
    truth = np.array([r["truth"] for r in rows])
    est = np.array([r["est"] for r in rows])
    fold = np.array([r["fold"] for r in rows])
    sd = np.array([r["sd"] for r in rows])
    att = np.array([r["atticizing"] for r in rows])

    cor = deshrink(truth, est, fold)

    print(f"{'':<22}{'MAE':>7}{'bias':>8}{'slope':>8}{'corr':>8}")
    for name, v in (("as fitted", est), ("de-shrunk", cor)):
        print(f"{name:<22}{np.abs(v-truth).mean():>7.0f}"
              f"{(v-truth).mean():>+8.0f}"
              f"{np.polyfit(truth, v, 1)[0]:>8.2f}"
              f"{np.corrcoef(v, truth)[0,1]:>8.3f}")

    print("\nprediction intervals from the held-out errors")
    print(f"{'':<22}{'+/- 50%':>10}{'+/- 80%':>10}{'+/- 95%':>10}")
    for name, v in (("as fitted", est), ("de-shrunk", cor)):
        q = conformal(v - truth)
        print(f"{name:<22}" + "".join(f"{q[L]:>10.0f}" for L in (0.5, 0.8, 0.95)))

    print(f"\nwhat the model claimed instead: median posterior SD "
          f"{np.median(sd):.0f} yr")
    print(f"  a 95% interval from that would be about "
          f"+/-{2*np.median(sd):.0f} yr and would cover "
          f"{float((np.abs(est-truth) <= 2*sd).mean())*100:.0f}% of texts")

    # coverage check on the conformal intervals, fold-wise out of sample
    cov = {}
    for L in (0.5, 0.8, 0.95):
        hit = []
        for k in np.unique(fold):
            m = fold == k
            q = np.quantile(np.abs(est - truth)[~m], L)
            hit += list(np.abs(est - truth)[m] <= q)
        cov[L] = float(np.mean(hit))
    print("\nout-of-fold coverage of the conformal intervals "
          "(nominal vs achieved)")
    for L, c in cov.items():
        print(f"  {L*100:>3.0f}%  ->  {c*100:>3.0f}%")

    print(f"\nAtticizers, de-shrunk: bias {np.mean(cor[att]-truth[att]):+.0f} yr "
          f"against {np.mean(cor[~att]-truth[~att]):+.0f} for everyone else")

    json.dump(dict(
        mae_fitted=float(np.abs(est - truth).mean()),
        mae_deshrunk=float(np.abs(cor - truth).mean()),
        slope_deshrunk=float(np.polyfit(truth, cor, 1)[0]),
        conformal_fitted=conformal(est - truth),
        conformal_deshrunk=conformal(cor - truth),
        coverage={str(k): v for k, v in cov.items()},
        atticizing_bias=float(np.mean(cor[att] - truth[att]))),
        open(os.path.join(H, "results", "calibration.json"), "w"), indent=1)
