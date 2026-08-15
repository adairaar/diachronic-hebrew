"""
Seed noise is 2 years.  Is step count also settled, or is 24000 simply where
every seed happens to stop?

The seed test answered one question and raised another.  Across four seeds the
same fold reproduces each text's date to within 2 years, so the per-text errors
are systematic rather than optimizer noise -- averaging seeds changed the fold
MAE from 228 to 229.  But reproducibility across seeds is not convergence.  All
four runs use the same schedule and the same number of steps, so all four can be
stopped at the same wrong place in the same way.

This refits fold 0 at 48000 steps and compares text by text against the 24000
step runs.  If the dates move, 24000 is a stopping point and not an answer.
"""
import os, json, importlib.util as ilu, time
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
def L(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s); s.loader.exec_module(m); return m
DATA, FIT, HO = L("data"), L("fit"), L("holdout2")

d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                    os.path.join(H, "data", "greek_manifest.json"))
hold = HO.fold_texts(d, 0)
mu, sd = DATA.mask_dates(d, hold)
t = time.time()
out = FIT.fit(d, mu, sd, steps=48000, seed=0,
              date_lo=HO.DATE_LO, date_hi=HO.DATE_HI, n_factor=6)
est, _, _ = HO.closed_form_dates(d, out, hold)
res = os.path.join(H, "results")
runs = [json.load(open(os.path.join(res, f))) for f in sorted(os.listdir(res))
        if f.startswith("seed_stab_")]
print(f"fold 0, 48000 steps ({(time.time()-t)/60:.0f} min)\n")
print(f"{'text':<30}{'true':>7}{'24k mean':>10}{'48k':>8}{'moved':>8}")
mv = []
for j, i in enumerate(hold):
    n = d["texts"][i]
    a = float(np.mean([r[n] for r in runs]))
    mv.append(est[j] - a)
    print(f"{n[:29]:<30}{d['prior_mu'][i]:>7.0f}{a:>10.0f}{est[j]:>8.0f}"
          f"{est[j]-a:>+8.0f}")
mv = np.array(mv)
truth = d["prior_mu"][hold].astype(float)
print(f"\nmedian move {np.median(np.abs(mv)):.0f} yr, max {np.abs(mv).max():.0f} yr")
print(f"MAE at 24k {np.mean([abs(np.mean([r[d['texts'][i]] for r in runs])-d['prior_mu'][i]) for i in hold]):.0f} yr")
print(f"MAE at 48k {np.abs(est-truth).mean():.0f} yr")
json.dump({d["texts"][i]: float(est[j]) for j, i in enumerate(hold)},
          open(os.path.join(res, "steps48k_fold0.json"), "w"), indent=1)
