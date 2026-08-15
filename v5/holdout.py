"""
Acceptance criterion (c): held-out validation with the prior removed.

One text at a time, the text's own scholarly date and sigma are replaced by NaN,
which the model reads as a flat prior across the corpus range.  Every other text
keeps its prior.  The model then has to place the held-out text using its
language and nothing else.

This is the test the v2 and v4 work never ran in this form.  Validating a text
while it still carries its own informative prior measures how well the model can
repeat what it was told, and a hierarchical model with per-text priors will
score very well on that while knowing nothing.  The number that matters is the
error here, against a flat prior, and the comparison is not against zero: it is
against what you would get by guessing the corpus midpoint, and against what you
would get if the anchor dates were meaningless.  Those baselines are computed
alongside.

Usage
    python holdout.py            all texts
    python holdout.py 8          a pilot on 8 texts spanning the date range
"""
import os
import sys
import json
import time
import importlib.util as ilu
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    s = ilu.spec_from_file_location(name, os.path.join(H, name + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data")
FIT = _load("fit")

DATE_LO, DATE_HI = -600.0, 500.0


def run(d, which, steps=24000, out_json=None, n_factor=6):
    # 24000, not the 6000 the first pilot used.  At 6000 steps the beta vector
    # from one run correlates 0.19 with the beta vector from a 12000-step run of
    # the same fit -- the two runs are not estimating the same thing.  12000 vs
    # 24000 gives 0.945 and a median date shift of 25 years.
    rows = []
    t0 = time.time()
    for n, i in enumerate(which):
        mu, sd = DATA.mask_dates(d, [i])
        out = FIT.fit(d, mu, sd, steps=steps, date_lo=DATE_LO, date_hi=DATE_HI,
                      n_factor=n_factor)
        est = float(out["date"][i])
        truth = float(d["prior_mu"][i])
        rows.append(dict(text=d["texts"][i], truth=truth, est=est,
                         err=est - truth, genre=str(d["genre_of_text"][i]),
                         register=str(d["register"][i]),
                         atticizing=bool(d["atticizing"][i]),
                         sd_vi=float(out["date_sd_vi"][i])))
        el = time.time() - t0
        print(f"[{n+1}/{len(which)}] {d['texts'][i][:34]:<36}"
              f"true {truth:>6.0f}   est {est:>6.0f}   err {est-truth:>+6.0f}"
              f"   ({el/60:.0f} min elapsed)", flush=True)
        if out_json:
            json.dump(rows, open(out_json, "w"), indent=1)
    return rows


def report(rows, d):
    err = np.array([r["err"] for r in rows])
    truth = np.array([r["truth"] for r in rows])
    est = np.array([r["est"] for r in rows])

    mid = 0.5 * (DATE_LO + DATE_HI)
    print(f"\nheld out {len(rows)} texts, prior removed for each")
    print(f"  MAE                       {np.abs(err).mean():>7.0f} yr")
    print(f"  median |err|              {np.median(np.abs(err)):>7.0f} yr")
    print(f"  bias (mean err)           {err.mean():>+7.0f} yr")
    if len(rows) > 2:
        print(f"  corr(est, truth)          {np.corrcoef(est, truth)[0,1]:>7.3f}")
    print("baselines on the same texts")
    print(f"  guess the corpus midpoint {np.abs(truth-mid).mean():>7.0f} yr")
    print(f"  guess the anchor mean     "
          f"{np.abs(truth-d['prior_mu'].mean()).mean():>7.0f} yr")


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    nf = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    order = np.argsort(d["prior_mu"])
    if n:
        which = order[np.linspace(0, len(order) - 1, n).astype(int)]
        tag = f"pilot{n}"
    else:
        which = order
        tag = "all"
    os.makedirs(os.path.join(H, "results"), exist_ok=True)
    path = os.path.join(H, "results", f"holdout_greek_{tag}_k{nf}.json")
    print(f"n_factor = {nf}\n", flush=True)
    rows = run(d, which, out_json=path, n_factor=nf)
    report(rows, d)
    print(f"\nwrote {path}")
