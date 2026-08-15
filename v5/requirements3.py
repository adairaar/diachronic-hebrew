"""
How many anchored texts?  Third attempt -- extrapolate the measured curve rather
than manufacture a corpus.

Two attempts to grow a synthetic corpus both failed validation, in opposite
directions.  Resampling real texts reused them and created matched pairs, which
made detection about twice as easy as reality.  Sampling new texts from the
observed between-text covariance plus chunk noise went the other way and stayed
about 25 points too pessimistic even after correcting the double-counted noise.
Each was a model of the corpus with its own unverifiable assumptions, and each
was wrong in a way only the validation revealed.

So: no generative model.  Detection is measured directly on real subsamples at
every size the corpus allows, a curve is fitted through those points, and the
size needed for 80% detection is read off it.  The only assumption is the shape
of the curve, and that assumption is testable -- fit using the small sizes only,
then predict a larger size that was held out.  For Greek the held-out point is
n = 24, which the fit never sees.  If the prediction misses, the extrapolation
is not trustworthy and the number is not reported.

For Hebrew the span is held at the observed 410 years rather than grown with n.
That is deliberate: the prophetic corpus does not extend past Amos at one end or
Zechariah 9-14 at the other, so more anchored prophetic books would fill the
existing range rather than widen it.  Any answer here is therefore about how
many texts, not how many centuries.
"""
import os
import sys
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
HD = _load("hebrew_data")
DET = _load("detectability")
R2 = _load("requirements2")

A_GREEK = 0.70


def curve_point(M, y, sel, n, rng, reps=20, draws=6):
    """Real detection rate at n texts, averaged over random subsamples."""
    out = []
    for _ in range(draws):
        idx = rng.choice(sel, n, replace=False)
        out.append(R2.real_detection(M, y, idx, A_GREEK, rng, reps=reps))
    return float(np.mean(out)), float(np.std(out))


def fit_logistic(ns, ps):
    """detection = 1 / (1 + exp(-(a + b log n))), by least squares on logit."""
    ns, ps = np.asarray(ns, float), np.clip(np.asarray(ps, float), 0.02, 0.98)
    z = np.log(ps / (1 - ps))
    b, a = np.polyfit(np.log(ns), z, 1)
    return a, b


def predict(a, b, n):
    return 1.0 / (1.0 + np.exp(-(a + b * np.log(n))))


def solve_for(a, b, target=0.8):
    return float(np.exp((np.log(target / (1 - target)) - a) / b))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "greek"
    rng = np.random.default_rng(0)

    if which == "greek":
        d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                            os.path.join(H, "data", "greek_manifest.json"))
        g = np.array([str(x) for x in d["genre_of_text"]])
        sel = np.where(g == "prose_history")[0]
        sizes, holdout = [8, 10, 12, 14, 17], 24
        label = "Greek prose_history"
    else:
        d = HD.load_hebrew(genres=("prophecy",), extra_units=())
        sel = np.where(~np.isnan(d["prior_mu"]))[0]
        sizes, holdout = [8, 10, 12, 14], 17
        label = "Hebrew prophecy"

    M, _ = DATA.text_means(d)
    y = d["prior_mu"].astype(float)
    span = y[sel].max() - y[sel].min()
    print(f"=== {label} ===")
    print(f"{len(sel)} anchored texts, span {span:.0f} years, "
          f"injected effect A = {A_GREEK} per century\n")

    print(f"  {'n':>4}{'detection':>12}{'sd':>8}")
    ns, ps = [], []
    for n in sizes:
        p, s = curve_point(M, y, sel, n, rng)
        ns.append(n); ps.append(p)
        print(f"  {n:>4}{p:>12.0%}{s:>8.0%}")

    a, b = fit_logistic(ns, ps)
    ph, sh = curve_point(M, y, sel, holdout, rng)
    pred = predict(a, b, holdout)
    print(f"\n  held out n = {holdout}: measured {ph:.0%}, "
          f"predicted from the smaller sizes {pred:.0%}, "
          f"error {abs(pred-ph):.0%}")
    ok = abs(pred - ph) <= 0.15
    print(f"  {'extrapolation validated' if ok else 'EXTRAPOLATION FAILS'}"
          f" (tolerance 15 points)")

    if ok:
        ns.append(holdout); ps.append(ph)
        a, b = fit_logistic(ns, ps)
        need = solve_for(a, b)
        print(f"\n  refit on all sizes: texts needed for 80% detection "
              f"of a Greek-sized effect = {need:.0f}")
        for n in (17, 24, 30, 40, 60, 80, 100):
            print(f"    n={n:>4}  predicted detection {predict(a,b,n):.0%}")
        json.dump(dict(sizes=ns, detection=ps, a=float(a), b=float(b),
                       needed_for_80=float(need), span=float(span),
                       holdout_error=float(abs(pred - ph))),
                  open(os.path.join(RES, f"requirements3_{which}.json"), "w"),
                  indent=1)
