"""
How strong would a diachronic signal have to be before we could see it?

A null result is worth nothing without this number.  "We found no chronological
signal inside the prophecy genre" is compatible with there being none, and
equally compatible with there being a large one that seventeen books and a
hundred and sixty chunks cannot resolve.  The distinction is the whole
difference between a finding and a shrug, and it is settled by injection: put a
diachronic signal of known size into the real corpus and find the size at which
the method starts seeing it.

The procedure, per corpus:

  1.  Take one genre's texts, their mean standardized profiles, and their dates.
  2.  Destroy whatever real chronology is present by permuting the dates among
      the texts.  Everything else -- genre, authorship, topic, the wildly uneven
      chunk counts, the feature covariance -- is left exactly as it is, so the
      simulation inherits the real corpus's difficulties rather than a tidy
      version of them.
  3.  Inject a synthetic signal: every text's profile is shifted by
      A * (date/100) * b, with b a random unit direction in feature space.  A is
      the shift, in standardized-feature units, produced by one century.
  4.  Run the same leave-one-book-out ridge used on the real data and record the
      rank correlation with the permuted dates.
  5.  Sweep A.  The floor is the smallest A detected in 80% of replicates,
      against the 95th percentile of the A = 0 null.

A is reported in three ways, because a number in abstract units persuades
nobody: as the per-century profile shift in standardized units, as the
equivalent per-feature shift if the signal is spread over twenty features, and
as a fraction of the distance between two genres' mean profiles -- the effect
size the corpus demonstrably CAN see, since genre separation is what every model
tonight has been finding instead of chronology.

Greek runs first.  It has a known answer at both ends: a real signal we have
measured, and genres with the same shape of problem as the Hebrew ones.  If the
floor computed this way is below the effect Greek actually shows, the method is
calibrated and the Hebrew number can be believed.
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
WRL = _load("within_register_linear")

AMPS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
REPS = 40


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def loo_rho(M, y):
    pred = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.setdiff1d(np.arange(len(y)), [i])
        xm, ym = M[tr].mean(0), y[tr].mean()
        w, _ = WRL.ridge_dual(M[tr] - xm, y[tr] - ym)
        pred[i] = ym + (M[i] - xm) @ w
    return spearman(pred, y)


def sweep(M, y, rng, amps=AMPS, reps=REPS):
    """Detection rate as a function of injected per-century shift."""
    n, p = M.shape
    out = {}
    null = []
    for a in amps:
        rhos = []
        for r in range(reps):
            ys = rng.permutation(y)                 # kill the real signal
            b = rng.normal(size=p)
            b /= np.linalg.norm(b)
            Ms = M + a * np.outer(ys / 100.0, b)
            rhos.append(loo_rho(Ms, ys))
        rhos = np.array(rhos)
        out[a] = rhos
        if a == 0.0:
            null = rhos
    thr = np.percentile(null, 95)
    floor = None
    for a in amps:
        if a > 0 and (out[a] > thr).mean() >= 0.8:
            floor = a
            break
    return out, thr, floor


def yardstick(M, group):
    """Distance between two group centroids, as an effect the corpus CAN see."""
    gs = sorted(set(group))
    ds = [np.linalg.norm(M[group == a].mean(0) - M[group == b].mean(0))
          for i, a in enumerate(gs) for b in gs[i + 1:]]
    return float(np.median(ds)) if ds else float("nan")


def equivalent_amplitude(out, rho_real):
    """The injected amplitude whose median rho matches the observed one.

    This is the number that makes the Hebrew result mean something.  A floor on
    its own says what the corpus could see; expressing the REAL signal on the
    same scale says whether the corpus should have seen a signal the size of the
    one Greek actually has.
    """
    amps = sorted(out)
    med = [np.median(out[a]) for a in amps]
    if rho_real <= med[0]:
        return 0.0
    for a0, a1, m0, m1 in zip(amps, amps[1:], med, med[1:]):
        if m0 <= rho_real <= m1 and m1 > m0:
            return float(a0 + (a1 - a0) * (rho_real - m0) / (m1 - m0))
    return float("nan") if rho_real > med[-1] else float("nan")


def report(name, M, y, group, rng, M_all=None, group_all=None,
           amps=None, reps=None):
    # amps/reps are threaded through rather than read from the module globals,
    # because sweep() binds them as default arguments at definition time and a
    # caller that sets detectability.AMPS afterwards is silently ignored.
    out, thr, floor = sweep(M, y, rng,
                            amps=AMPS if amps is None else amps,
                            reps=REPS if reps is None else reps)
    rho_real = loo_rho(M, y)
    a_real = equivalent_amplitude(out, rho_real)
    span = y.max() - y.min()
    print(f"\n=== {name} ===")
    print(f"{len(y)} texts, {M.shape[1]} features, span {span:.0f} years")
    print(f"  {'per-century shift A':>21}{'median rho':>12}{'detected':>10}")
    for a, r in out.items():
        det = (r > thr).mean()
        print(f"  {a:>21.2f}{np.median(r):>12.3f}{det:>10.0%}")
    print(f"  null 95th percentile rho = {thr:.3f}")
    print(f"  the REAL signal here: rho {rho_real:+.3f}"
          + ("" if np.isnan(a_real) else
             f"  == an injected shift of A {a_real:.2f} per century"))
    if floor is None:
        print("  NO detection floor within the swept range")
    else:
        # the yardstick has to come from the whole corpus: within one genre
        # there are no between-genre pairs to measure.
        yd = yardstick(M_all if M_all is not None else M,
                       group_all if group_all is not None else group)
        total = floor * span / 100.0
        print(f"\n  detection floor A* = {floor:.2f} per century")
        print(f"    across the {span:.0f}-year span that is a total profile "
              f"shift of {total:.2f}")
        print(f"    if spread over 20 features, {floor/np.sqrt(20):.3f} SD "
              f"per feature per century")
        print(f"    the median distance between two genre centroids is "
              f"{yd:.2f}, so the smallest detectable")
        print(f"    diachronic effect is {100*total/yd:.0f}% of a genre "
              f"difference")
    return dict(threshold=float(thr), floor=floor,
                rho_real=float(rho_real), amplitude_of_real=float(a_real),
                median_rho={str(a): float(np.median(r)) for a, r in out.items()},
                detection={str(a): float((r > thr).mean())
                           for a, r in out.items()})


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "greek"
    rng = np.random.default_rng(0)
    res = {}

    if which == "greek":
        d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                            os.path.join(H, "data", "greek_manifest.json"))
        M, _ = DATA.text_means(d)
        y = d["prior_mu"].astype(float)
        g = np.array([str(x) for x in d["genre_of_text"]])
        for grp in ("prose_history", "prose_philosophy"):
            m = g == grp
            res[grp] = report(f"Greek {grp}", M[m], y[m], g[m], rng,
                              M_all=M, group_all=g)
    else:
        d = HD.load_hebrew(genres=("prophecy",), extra_units=())
        M, _ = DATA.text_means(d)
        y = d["prior_mu"].astype(float)
        ok = ~np.isnan(y)
        da = HD.load_hebrew(genres=("prophecy", "narrative", "poetry",
                                   "wisdom", "apocalyptic"), extra_units=())
        Ma, _ = DATA.text_means(da)
        ga = np.array([str(x) for x in da["genre_of_text"]])
        res["prophecy"] = report("Hebrew prophecy", M[ok], y[ok],
                                 np.array(["prophecy"] * int(ok.sum())), rng,
                                 M_all=Ma, group_all=ga)

    json.dump(res, open(os.path.join(RES, f"detectability_{which}.json"), "w"),
              indent=1)
