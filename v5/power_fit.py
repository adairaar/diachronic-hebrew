"""
Fit the measured power curves and bootstrap the required corpus size.

Detection outcomes were measured as Bernoulli trials at several corpus sizes
(power_curve.py).  Here they are fitted by logistic regression on log(n), and
the size needed for 80% detection is read off.  Uncertainty comes from a
bootstrap over the trials, and the interval is reported as it falls -- including
the case where the upper end is unbounded, which is the honest answer whenever
the fitted slope can approach zero.

Three fits, in increasing order of assumption:

  free        both intercept and slope from the corpus's own trials
  transfer    slope fixed to Greek's, intercept from the corpus's trials
  test        whether the transfer is legitimate at all, by checking Greek's
              slope against the other corpus's observed points

The transfer is worth attempting only because Greek's curve is measured across
the informative range -- 10% to 100% -- where a slope is well determined, while
Hebrew's sits between 10% and 30%, where it is not.  If the transferred slope
misfits Hebrew's points, that is itself a result: power grows more slowly with
sample size in the Hebrew corpus, and no amount of borrowing fixes it.
"""
import os
import json
import glob
import numpy as np
import importlib.util as ilu

H = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(H, "results", "power")
_s = ilu.spec_from_file_location("pc", os.path.join(H, "power_curve.py"))
PC = ilu.module_from_spec(_s); _s.loader.exec_module(PC)


def load(which):
    ns, outs = [], []
    for p in sorted(glob.glob(os.path.join(RES, f"{which}_n*.json"))):
        j = json.load(open(p))
        ns.append(j["n"]); outs.append(np.array(j["outcomes"]))
    o = np.argsort(ns)
    return [ns[i] for i in o], [outs[i] for i in o]


def flatten(ns, outs):
    x = np.concatenate([np.full(len(o), np.log(n)) for n, o in zip(ns, outs)])
    y = np.concatenate(outs).astype(float)
    return x, y


def boot(ns, outs, rng, reps=2000, fixed_slope=None):
    """Bootstrap the required n, resampling trials within each size."""
    need = []
    for _ in range(reps):
        xs, ys = [], []
        for n, o in zip(ns, outs):
            idx = rng.integers(len(o), size=len(o))
            xs.append(np.full(len(o), np.log(n)))
            ys.append(o[idx].astype(float))
        a, b = PC.glm(np.concatenate(xs), np.concatenate(ys),
                      fixed_slope=fixed_slope)
        need.append(PC.need(a, b))
    return np.array(need)


def summarize(label, need, have):
    fin = need[np.isfinite(need)]
    inf = 100 * (1 - len(fin) / len(need))
    q = np.percentile(fin, [2.5, 50, 97.5]) if len(fin) else [np.nan] * 3
    print(f"  {label:<22}median {q[1]:>8.0f}   95% CI "
          f"{q[0]:>7.0f} to {q[2]:>8.0f}"
          + (f"   ({inf:.0f}% of resamples unbounded)" if inf > 0.5 else ""))
    return dict(median=float(q[1]), lo=float(q[0]), hi=float(q[2]),
                pct_unbounded=float(inf), have=int(have))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    out = {}

    gn, go = load("greek")
    hn, ho = load("hebrew")
    print("measured detection of a Greek-sized effect (A = 0.70/century)\n")
    for lbl, ns, os_ in (("Greek prose_history", gn, go),
                         ("Hebrew prophecy+apoc", hn, ho)):
        print(f"  {lbl}")
        for n, o in zip(ns, os_):
            se = np.sqrt(o.mean() * (1 - o.mean()) / len(o))
            print(f"    n={n:>3}   {o.mean():>6.1%}  +/- {se:>4.1%}"
                  f"   ({len(o)} trials)")

    xg, yg = flatten(gn, go)
    ag, bg = PC.glm(xg, yg)
    print(f"\nGreek slope in log(n): {bg:.2f}   "
          f"-> 80% detection at n = {PC.need(ag, bg):.0f} (have {len(gn) and 24})")

    # is the Greek slope legitimate for Hebrew?
    xh, yh = flatten(hn, ho)
    ah, bh = PC.glm(xh, yh)
    ah_t, _ = PC.glm(xh, yh, fixed_slope=bg)
    dev_free = -2 * np.sum(yh * np.log(1 / (1 + np.exp(-(ah + bh * xh))) + 1e-12)
                           + (1 - yh) * np.log(1 - 1 / (1 + np.exp(-(ah + bh * xh))) + 1e-12))
    p_t = 1 / (1 + np.exp(-(ah_t + bg * xh)))
    dev_tr = -2 * np.sum(yh * np.log(p_t + 1e-12)
                         + (1 - yh) * np.log(1 - p_t + 1e-12))
    print(f"Hebrew slope in log(n): {bh:.2f}")
    print(f"  transfer test: deviance {dev_free:.0f} free vs {dev_tr:.0f} "
          f"with Greek's slope, difference {dev_tr-dev_free:.0f} on 1 df")
    ok = (dev_tr - dev_free) < 3.84
    print(f"  {'transfer is admissible' if ok else 'TRANSFER REJECTED'} "
          f"(chi-square 3.84 at p=0.05)")

    print("\nrequired number of anchored texts for 80% detection")
    out["greek_free"] = summarize("Greek, free", boot(gn, go, rng), 24)
    out["hebrew_free"] = summarize("Hebrew, free", boot(hn, ho, rng), 18)
    if ok:
        out["hebrew_transfer"] = summarize(
            "Hebrew, Greek slope", boot(hn, ho, rng, fixed_slope=bg), 18)
    json.dump(out, open(os.path.join(H, "results", "power_fit.json"), "w"),
              indent=1)
