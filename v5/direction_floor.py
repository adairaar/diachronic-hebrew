"""
Does the direction of an injected signal change how easily it is detected?

The detectability floor is measured by injecting a shift along a RANDOM unit
direction in feature space.  A draft of the paper asserted that this makes the
floor conservative, on the reasoning that a real diachronic change would fall in
directions the features represent well.  That reasoning was not tested and it is
not obviously right, because two effects pull against each other.

  ridge shrinkage    the estimator is a penalised regression, and penalised
                     regression recovers high-variance directions far better
                     than low-variance ones.  A random direction in 576
                     dimensions puts most of its mass in the low-variance tail,
                     where the penalty shrinks hardest.  That argues the random
                     injection is HARD to detect and the floor is conservative.
  competing variance a high-variance direction already varies a great deal for
                     reasons that have nothing to do with date, so a fixed
                     injected amplitude is a smaller fraction of the variation
                     along it.  That argues the opposite.

Which dominates is an empirical question about this corpus, so it is measured
rather than argued.  The same injection is run along six kinds of direction:

  random        the paper's current procedure, as a control
  pc1, pc3      the leading principal directions of the book-mean matrix
  low           a direction from the low-variance tail
  era           the observed pre-exilic/exilic centroid difference, i.e. a
                direction the corpus really does vary along for reasons that
                are at least partly chronological
  sparse        a shift confined to twenty features, which is closer to how a
                morphosyntactic change would actually present than a dense
                rotation through all 576

If the floor is much lower along structured directions than along random ones,
the published floor is conservative and the paper should say so.  If it is not,
the claim should be dropped.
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


DET = _load("detectability")
HD = _load("hebrew_data")
DATA = _load("data")

AMPS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
REPS = 150


def directions(M, y, rng):
    """A generator of (name, sampler) pairs; the sampler returns a unit vector."""
    n, p = M.shape
    C = M - M.mean(0)
    U, S, Vt = np.linalg.svd(C, full_matrices=False)

    def unit(v):
        return v / (np.linalg.norm(v) + 1e-12)

    pc1 = unit(Vt[0])
    pc3 = unit(Vt[:3].mean(0))
    low = unit(Vt[min(len(Vt) - 1, 12)])
    early, late = y > -586, y <= -586
    era = unit(M[late].mean(0) - M[early].mean(0)) if early.any() and late.any() \
        else pc1

    def rand():
        return unit(rng.normal(size=p))

    def sparse():
        v = np.zeros(p)
        idx = rng.choice(p, 20, replace=False)
        v[idx] = rng.normal(size=20)
        return unit(v)

    return [("random", rand),
            ("pc1", lambda: pc1),
            ("top-3 mean", lambda: pc3),
            ("low-variance", lambda: low),
            ("era direction", lambda: era),
            ("sparse (20 feats)", sparse)]


def floor_for(M, y, sampler, rng, amps=AMPS, reps=REPS):
    out = {}
    null = None
    for a in amps:
        rhos = []
        for _ in range(reps):
            ys = rng.permutation(y)
            b = sampler()
            rhos.append(DET.loo_rho(M + a * np.outer(ys / 100.0, b), ys))
        rhos = np.array(rhos)
        out[a] = rhos
        if a == 0.0:
            null = rhos
    thr = float(np.percentile(null, 95))
    rates = {a: float((out[a] > thr).mean()) for a in amps}
    fl = next((a for a in amps if a > 0 and rates[a] >= 0.8), None)
    return rates, thr, fl


if __name__ == "__main__":
    d = HD.load_hebrew(genres=("prophecy",), extra_units=())
    M, _ = DATA.text_means(d)
    y = np.asarray(d["prior_mu"], float)
    ok = ~np.isnan(y)
    M, y = M[ok], y[ok]
    print(f"{M.shape[0]} books, {M.shape[1]} features\n")

    rng = np.random.default_rng(0)
    hdr = "  " + f"{'direction':<20}" + "".join(f"{a:>7.2f}" for a in AMPS[1:]) \
          + f"{'floor':>8}"
    print(hdr)
    out = {}
    for name, sampler in directions(M, y, rng):
        rates, thr, fl = floor_for(M, y, sampler, rng)
        out[name] = dict(rates={str(k): v for k, v in rates.items()},
                         threshold=thr,
                         floor=(fl if fl is not None else None))
        row = "".join(f"{rates[a]:>7.0%}" for a in AMPS[1:])
        print(f"  {name:<20}{row}{(f'{fl:.2f}' if fl else '>3.0'):>8}")

    json.dump(out, open(os.path.join(RES, "direction_floor.json"), "w"),
              indent=1)
    print("\n  wrote results/direction_floor.json")
