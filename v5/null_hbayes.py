"""
Acceptance criterion (a) on HBayes itself.

This is the test that killed v4: permute the anchor dates among texts, refit end
to end, and re-estimate the held-out texts.  If estimates made from scrambled
anchors are as good as estimates made from real ones, the method is reading
structure -- genre composition, corpus shape, where the data is dense -- and not
chronology.  v4 ran this on the ordering of anchors, where it passed, and never
on the estimates, where it did not.

Cost forces a small design.  One HBayes fit is about five minutes at 12000 steps, so 500 permutations of a full 7-fold pass is out of
reach.  Instead: two folds, 18 held-out texts, and a permutation distribution
built one fit at a time in the background.  The comparison is matched -- the
same 18 texts, the same folds, the same step count, real anchors against
permuted ones -- so the loss of power falls on the size of the null sample
rather than on its validity.

Permutation is within genre.  Free permutation destroys the genre-to-date
association as well as the language-to-date mapping, which makes it too easy to
beat; if the estimates are really genre membership in disguise, only the
within-genre null exposes it.  Anchors are permuted among the texts that keep
their priors; the held-out texts have flat priors either way, and are always
scored against their true dates.

12000 steps rather than 24000, because the beta vectors from those two lengths
correlate 0.945 and the doubling costs twice the null sample.  The real run is
repeated at 12000 so nothing is compared across step counts.
"""
import os
import sys
import json
import time
import importlib.util as ilu
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))


def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data")
FIT = _load("fit")
HO = _load("holdout2")

STEPS = 12000
NFOLD_USED = 2


def held_out(d):
    return np.concatenate([HO.fold_texts(d, k) for k in range(NFOLD_USED)])


def one_run(d, seed, permute):
    """Fit once and score the held-out texts against their TRUE dates."""
    hold = held_out(d)
    mu, sd = DATA.mask_dates(d, hold)

    if permute:
        rng = np.random.default_rng(seed)
        g = np.array([str(x) for x in d["genre_of_text"]])
        anchored = ~np.isnan(mu)
        for gg in np.unique(g):
            m = anchored & (g == gg)
            idx = np.where(m)[0]
            if len(idx) > 1:
                p = rng.permutation(idx)
                mu[idx], sd[idx] = mu[p], sd[p]

    out = FIT.fit(d, mu, sd, steps=STEPS, seed=seed,
                  date_lo=HO.DATE_LO, date_hi=HO.DATE_HI, n_factor=6)
    est, _, _ = HO.closed_form_dates(d, out, hold)
    truth = d["prior_mu"][hold].astype(float)
    return (float(np.abs(est - truth).mean()),
            float(np.corrcoef(est, truth)[0, 1]))


if __name__ == "__main__":
    #  python null_hbayes.py real          the reference run
    #  python null_hbayes.py <seed>        one permutation
    #  python null_hbayes.py report        summarize what has finished
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    arg = sys.argv[1] if len(sys.argv) > 1 else "report"
    res = os.path.join(H, "results")

    if arg == "report":
        real = json.load(open(os.path.join(res, "null_hb_real.json")))
        draws = []
        for f in sorted(os.listdir(res)):
            if f.startswith("null_hb_perm") and f.endswith(".json"):
                draws.append(json.load(open(os.path.join(res, f))))
        mae = np.array([x["mae"] for x in draws])
        r = np.array([x["corr"] for x in draws])
        print(f"real anchors: MAE {real['mae']:.0f} yr, corr {real['corr']:.3f}")
        print(f"within-genre permutations: {len(draws)} draws")
        if len(draws):
            print(f"  MAE   median {np.median(mae):>5.0f}   range "
                  f"{mae.min():.0f} to {mae.max():.0f}   "
                  f"P(null <= real) = {(mae <= real['mae']).mean():.3f}")
            print(f"  corr  median {np.median(r):>+5.3f}   range "
                  f"{r.min():+.3f} to {r.max():+.3f}   "
                  f"P(null >= real) = {(r >= real['corr']).mean():.3f}")
            print(f"\n  with {len(draws)} draws the smallest reachable "
                  f"p-value is {1.0/(len(draws)+1):.3f}")
    elif arg == "real":
        p = os.path.join(res, "null_hb_real.json")
        if os.path.exists(p):
            print("real run already done")
        else:
            t = time.time()
            mae, corr = one_run(d, 0, permute=False)
            json.dump(dict(mae=mae, corr=corr), open(p, "w"))
            print(f"real  MAE {mae:.0f}  corr {corr:+.3f}  "
                  f"({(time.time()-t)/60:.0f} min)", flush=True)
    else:
        s = int(arg)
        p = os.path.join(res, f"null_hb_perm{s:03d}.json")
        if os.path.exists(p):
            print(f"permutation {s} already done")
        else:
            t = time.time()
            mae, corr = one_run(d, s, permute=True)
            json.dump(dict(seed=s, mae=mae, corr=corr), open(p, "w"))
            print(f"perm {s:>3}  MAE {mae:.0f}  corr {corr:+.3f}  "
                  f"({(time.time()-t)/60:.0f} min)", flush=True)
