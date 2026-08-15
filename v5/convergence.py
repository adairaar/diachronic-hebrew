"""
Has the hierarchical fit converged, and at what cost?

The seven-fold pass and the structural null disagreed on the same texts, and a
step-count probe made it worse rather than clearer: fold 0 scored correlation
+0.568 at 6,000 steps, +0.196 at 12,000 and +0.369 at 24,000, all at the same
seed.  Non-monotone in the amount of optimization is not a pattern any converged
optimizer produces.

The reason is in fit(): the learning rate follows

    optax.warmup_cosine_decay_schedule(..., decay_steps=steps)

so the schedule is a function of the total step count.  Running 6,000 steps and
running 24,000 steps are not the same optimizer run for different lengths; they
are three different learning-rate trajectories, each annealing to a hundredth of
its peak by its own final step.  Comparing them tells us nothing about
convergence, which is why the probe looked incoherent.

Convergence therefore has to be measured, not inferred, and it needs two
quantities that the earlier work never separated:

  optimization noise   the same data and the same schedule, different seed.  If
                       held-out estimates move when only the seed moves, the
                       reported number is a draw and not a measurement.
  schedule dependence  the same seed, longer schedule.  If estimates keep moving
                       as the schedule lengthens, the fit has not arrived.

A configuration is converged when both are small: seeds agree with each other,
and lengthening the schedule stops changing the answer.  Until then the
hierarchical arm should not be quoted.

Each fit is one process, appending one JSON line, so an interrupted sweep loses
at most the fit in flight.  Usage:

    python convergence.py <steps> <seed>     one fit, appended to the log
    python convergence.py report             summarize what has finished
"""
import os
import sys
import json
import time

import numpy as np
import importlib.util as ilu
from scipy.stats import spearmanr

H = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(H, "results", "convergence.jsonl")


def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA, FIT, HO = _load("data"), _load("fit"), _load("holdout2")


def one(steps, seed):
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    hold = HO.fold_texts(d, 0)
    mu, sd = DATA.mask_dates(d, hold)
    t0 = time.time()
    out = FIT.fit(d, mu, sd, steps=steps, seed=seed,
                  date_lo=HO.DATE_LO, date_hi=HO.DATE_HI, n_factor=6)
    est, _, _ = HO.closed_form_dates(d, out, hold)
    truth = d["prior_mu"][hold].astype(float)
    losses = np.asarray(out["losses"], dtype=float)

    # Is the ELBO still moving at the end?  Compare the last 2% of the trace
    # with the 2% before it, scaled by the total descent, so the number is
    # comparable across step counts and across data sizes.
    k = max(50, len(losses) // 50)
    tail_drop = float(losses[-2 * k:-k].mean() - losses[-k:].mean())
    total_drop = float(losses[:k].mean() - losses[-k:].mean())
    rel_tail = tail_drop / total_drop if total_drop > 0 else np.nan

    beta = np.asarray(out["beta"], dtype=float).ravel()
    rec = dict(steps=steps, seed=seed,
               mae=float(np.abs(est - truth).mean()),
               pearson=float(np.corrcoef(est, truth)[0, 1]),
               spearman=float(spearmanr(est, truth).statistic),
               final_elbo=float(losses[-k:].mean()),
               tail_drop=tail_drop, total_drop=total_drop,
               rel_tail_drop=rel_tail,
               beta_norm=float(np.linalg.norm(beta)),
               beta=beta.tolist(),
               minutes=round((time.time() - t0) / 60.0, 1))
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"steps {steps:>7} seed {seed}: MAE {rec['mae']:>5.0f}  "
          f"corr {rec['pearson']:+.3f}  ELBO {rec['final_elbo']:.4g}  "
          f"tail drop {rel_tail:.2e} of total  ({rec['minutes']} min)")
    return rec


def report():
    if not os.path.exists(LOG):
        return print("nothing run yet")
    recs = [json.loads(l) for l in open(LOG)]
    by = {}
    for r in recs:
        by.setdefault(r["steps"], []).append(r)

    print(f"\n  {'steps':>8}{'n':>4}{'MAE mean':>10}{'sd':>7}"
          f"{'corr mean':>11}{'sd':>7}{'ELBO':>12}{'tail/total':>12}")
    for s in sorted(by):
        g = by[s]
        mae = np.array([x["mae"] for x in g])
        cor = np.array([x["pearson"] for x in g])
        el = np.array([x["final_elbo"] for x in g])
        tl = np.array([x["rel_tail_drop"] for x in g])
        sd_m = mae.std(ddof=1) if len(g) > 1 else np.nan
        sd_c = cor.std(ddof=1) if len(g) > 1 else np.nan
        print(f"  {s:>8}{len(g):>4}{mae.mean():>10.0f}{sd_m:>7.0f}"
              f"{cor.mean():>11.3f}{sd_c:>7.3f}{el.mean():>12.4g}"
              f"{tl.mean():>12.1e}")

    # Do the fitted date directions agree across seeds at the same schedule?
    # Held-out estimates could agree by accident while beta points elsewhere.
    print(f"\n  cosine between beta vectors, seed pairs at the same schedule")
    for s in sorted(by):
        g = by[s]
        if len(g) < 2:
            continue
        B = np.array([x["beta"] for x in g])
        cs = [float(B[i] @ B[j] / (np.linalg.norm(B[i]) * np.linalg.norm(B[j])))
              for i in range(len(B)) for j in range(i + 1, len(B))]
        print(f"    {s:>8}: {len(cs)} pairs, cosine "
              f"{min(cs):+.3f} to {max(cs):+.3f}, mean {np.mean(cs):+.3f}")

    print("\n  converged would mean: corr sd across seeds small, the ELBO's")
    print("  tail drop a negligible fraction of its total descent, and both")
    print("  stable as the schedule lengthens.")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        one(int(sys.argv[1]), int(sys.argv[2]))
