"""
Is HBayes's weak within-genre showing underfitting, over-optimization, or real?

The seven-fold pass and the structural null disagree on the same 18 texts: the
null reports MAE 191 and correlation +0.529, the seven-fold pass 282 and +0.374.
Two settings differ between them, so neither can be blamed yet.

  steps      the null fits 12,000 SVI steps, the seven-fold pass 24,000
  masking    the null masks all 18 texts in one fit; the seven-fold pass masks
             9 at a time in two fits, so it trains on more anchors

More anchors and more optimization should both help.  Both are worse.  That
combination points at over-optimization -- SVI driving the variational fit
further into the anchored texts than generalizes -- but pointing is not
measuring, so this refits fold 0 at each step count with everything else held
fixed.  Fold 0 at 24,000 is already on disk at MAE 335, correlation +0.369.
"""
import os, sys, json, importlib.util as ilu
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s); s.loader.exec_module(m); return m

DATA, FIT, HO = _load("data"), _load("fit"), _load("holdout2")

if __name__ == "__main__":
    steps = int(sys.argv[1])
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    hold = HO.fold_texts(d, 0)
    mu, sd = DATA.mask_dates(d, hold)
    out = FIT.fit(d, mu, sd, steps=steps, seed=0,
                  date_lo=HO.DATE_LO, date_hi=HO.DATE_HI, n_factor=6)
    est, _, _ = HO.closed_form_dates(d, out, hold)
    truth = d["prior_mu"][hold].astype(float)
    mae = float(np.abs(est - truth).mean())
    corr = float(np.corrcoef(est, truth)[0, 1])
    print(f"fold 0 @ {steps} steps: MAE {mae:.0f}  corr {corr:+.3f}")
    p = os.path.join(H, "results", f"steps_probe_{steps}.json")
    json.dump(dict(steps=steps, mae=mae, corr=corr, n=len(hold)), open(p, "w"))
