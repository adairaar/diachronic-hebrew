"""
Is the fit converged, and does the answer depend on the optimizer?

This exists because it caught a real error.  Six thousand Adam steps at lr 0.01
produced a flat-looking ELBO curve, sensible posterior means, and a data share
of 0.99 for all sixty-three Greek texts -- which would have been reported as
"criterion (b) passes comfortably".  It was the variational scales sitting
almost exactly where they were initialized.  Raising the learning rate moved the
median date scale from 0.12 to 0.45 and the data shares with it.

So no quantity from fit() is reported unless it is stable between a run and a
run of twice the length.  What is checked is what gets quoted: the date
estimates, the variational scales behind criterion (b), and the beta vector
behind criterion (d).
"""
import os
import importlib.util as ilu
import time
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))


def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data")
FIT = _load("fit")


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    runs = {}
    for steps in (6000, 12000, 24000):
        t = time.time()
        out = FIT.fit(d, d["prior_mu"], d["prior_sd"], steps=steps)
        runs[steps] = out
        sc = np.array(out["params"]["d_raw_auto_scale"])
        sh = FIT.data_share(out)
        var, tau = FIT.decompose(out, d)
        print(f"{steps:>6} steps  {time.time()-t:>5.0f} s  "
              f"ELBO {out['losses'][-1]:>12.0f}  "
              f"date scale med {np.median(sc):.3f}  "
              f"data share med {np.nanmedian(sh):.2f}  "
              f"date var {var['date   beta[f]*d/100']:.4f}", flush=True)

    keys = sorted(runs)
    print("\nstability between successive run lengths")
    for a, b in zip(keys, keys[1:]):
        da, db = runs[a]["date"], runs[b]["date"]
        ba, bb = runs[a]["beta"], runs[b]["beta"]
        print(f"  {a} vs {b}: max date shift {np.abs(da-db).max():>5.0f} yr, "
              f"median {np.median(np.abs(da-db)):>4.0f} yr, "
              f"corr(beta) {np.corrcoef(ba, bb)[0,1]:.3f}")
    np.save(os.path.join(H, "results", "converged_dates.npy"),
            np.array([runs[k]["date"] for k in keys]))
