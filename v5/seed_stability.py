"""
How much of an HBayes date estimate is the model, and how much is the seed?

Two facts sit badly together.  On fold 0 HBayes places Thucydides at -409
against a true -410, which is not luck at that precision.  On the same fold it
places Plato's Laws at +160 against a true -350.  A model that is exact on one
classical Attic prose author and five centuries out on another is not showing a
uniform lack of signal; it is showing instability.

The convergence study already hinted at this and I did not follow it up: between
a 12000-step and a 24000-step run of the identical fit, the median text moved 25
years but the worst moved 271.  Some coordinates of this posterior are not
converged even at 24000 steps, and if which coordinates depends on the random
seed then a single run's per-text estimate is partly an artifact of where the
optimizer happened to go.

This refits the same fold under several seeds and reports, per text, the spread
of the estimate across seeds.  Texts whose estimate swings by hundreds of years
across seeds are not being estimated at all, and averaging across seeds is the
minimum fix.  Texts that are stable across seeds can be believed to the extent
anything here can.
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

FOLD = 0
STEPS = 24000


def one(d, seed):
    hold = HO.fold_texts(d, FOLD)
    mu, sd = DATA.mask_dates(d, hold)
    out = FIT.fit(d, mu, sd, steps=STEPS, seed=seed,
                  date_lo=HO.DATE_LO, date_hi=HO.DATE_HI, n_factor=6)
    est, _, _ = HO.closed_form_dates(d, out, hold)
    return {d["texts"][i]: float(est[j]) for j, i in enumerate(hold)}


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    res = os.path.join(H, "results")
    arg = sys.argv[1] if len(sys.argv) > 1 else "report"

    if arg == "report":
        runs = []
        for f in sorted(os.listdir(res)):
            if f.startswith("seed_stab_") and f.endswith(".json"):
                runs.append(json.load(open(os.path.join(res, f))))
        print(f"{len(runs)} seeds, fold {FOLD}, {STEPS} steps\n")
        if not runs:
            raise SystemExit
        names = list(runs[0])
        truth = {d["texts"][i]: float(d["prior_mu"][i])
                 for i in range(d["n_text"])}
        print(f"{'text':<30}{'true':>7}{'mean est':>10}{'sd':>8}"
              f"{'range':>18}")
        sds = []
        for n in names:
            v = np.array([r[n] for r in runs])
            sds.append(v.std())
            print(f"{n[:29]:<30}{truth[n]:>7.0f}{v.mean():>10.0f}"
                  f"{v.std():>8.0f}"
                  f"{f'{v.min():.0f} to {v.max():.0f}':>18}")
        print(f"\nacross-seed SD: median {np.median(sds):.0f} yr, "
              f"max {max(sds):.0f} yr")
        print("this is pure optimizer noise -- same data, same model, "
              "same step count")
        mean_err = [abs(np.mean([r[n] for r in runs]) - truth[n]) for n in names]
        single = [abs(runs[0][n] - truth[n]) for n in names]
        print(f"\nMAE, single seed        {np.mean(single):>5.0f} yr")
        print(f"MAE, averaged over seeds{np.mean(mean_err):>5.0f} yr")
    else:
        s = int(arg)
        p = os.path.join(res, f"seed_stab_{s:02d}.json")
        if os.path.exists(p):
            print(f"seed {s} already done")
        else:
            t = time.time()
            r = one(d, s)
            json.dump(r, open(p, "w"), indent=1)
            print(f"seed {s} done ({(time.time()-t)/60:.0f} min)", flush=True)
