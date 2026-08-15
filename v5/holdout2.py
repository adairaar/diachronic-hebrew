"""
Held-out validation, done the way the model actually supports.

Criterion (c) run through holdout.py gave MAE 302 and correlation +0.246 at
K=6, worse than guessing the corpus midpoint.  The factor ablation looked like
it confirmed a diagnosis and instead refuted it: K=0 was worse still, at
correlation -0.552.

The failure was not in the model.  Taking the SAME fitted parameters from the
K=6 fit and recovering every text's date in closed form gives MAE 152 and
correlation 0.650, on a model that had just been declared broken.  What failed
was the step in between.  holdout.py read the held-out date off the variational
location for d_raw, which asks mean-field Adam to locate one parameter under a
317-year flat prior while forty-seven thousand others are also moving.  It does
not get there.

The ablation numbers make sense in hindsight and are worth keeping, because they
say the factors are load-bearing in the opposite direction from what I claimed.
At K=0, beta has norm 9.87: it is the only between-text term left, so it
absorbs every non-chronological difference between texts and stops being a date
direction at all.  At K=6 its norm is 1.32.  The factors are what let beta mean
something.

So the date is not estimated by SVI here.  Conditional on the feature
parameters, a text's date has a Gaussian posterior in closed form -- the model
is linear in d -- and that posterior is what gets reported, with a variance that
comes from the data rather than from wherever the optimizer stopped:

    precision  =  n_p[t] * SUM_f beta_f^2 / (sigma_f^2 * 100^2)  +  1/s[t]^2
    mean       =  precision^-1 * ( SUM_{p,f} r[p,f] beta_f / (sigma_f^2 * 100)
                                   + m[t]/s[t]^2 )

with r the residual after alpha, genre and the text's own factor scores.  This
also gives criterion (b) a defensible denominator: the data's share of posterior
precision is now a ratio of two quantities that both mean something, rather than
a comparison against a variational scale that was still near its initial value.

Validation is 7-fold rather than leave-one-out, purely for cost: 63 separate
fits at 24000 steps is about five hours, seven is half an hour.  Every text in a
fold has its informative prior replaced by the flat range prior, so no text is
dated using its own scholarly date, which is what criterion (c) requires.  Their
passages remain in the fit -- the criterion removes the prior, not the data.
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
MODEL = _load("model")

DATE_LO, DATE_HI = -600.0, 500.0


def closed_form_dates(d, out, hold, use_factors=True):
    """Gaussian posterior for each held-out text's date, given the fit.

    Returns (mean, sd) arrays indexed like hold.  The prior contribution is the
    flat range prior, which is what these texts were fitted under.
    """
    import jax.numpy as jnp
    med = out["med"]
    alpha = np.array(med["alpha"])
    beta = np.array(med["beta"])
    O = lambda a: np.array(MODEL._orthogonalize(jnp.array(np.array(a)),
                                                jnp.array(beta)))
    ortho = out.get("ortho", True)
    gamma = O(med["gamma"]) if ortho else np.array(med["gamma"])
    delta = O(med["delta"]) if ortho else np.array(med["delta"])
    sigma = np.exp(np.array(med["log_sigma"]))
    w = 1.0 / sigma ** 2

    eff = np.zeros((d["n_text"], d["n_feat"]))
    if use_factors and "lam" in med:
        eff = np.array(med["z"]) @ O(med["lam"])

    gidx = np.array([d["genres"].index(g) for g in d["genre_of_text"]])
    ridx = d["reg_of_text"]
    M, cnt = DATA.text_means(d)

    dc = out.get("date_center")
    s0 = (DATE_HI - DATE_LO) / np.sqrt(12.0)
    mu0 = 0.5 * (DATE_LO + DATE_HI)
    if dc is not None:
        mu0 = 0.0          # the flat prior is now on the deviation, not the date

    mean, sd = [], []
    for i in hold:
        r = M[i] - alpha - gamma[gidx[i]] - delta[ridx[i]] - eff[i]
        prec_data = cnt[i] * (w * beta ** 2).sum() / 100.0 ** 2
        prec = prec_data + 1.0 / s0 ** 2
        num = cnt[i] * (r * w * beta).sum() / 100.0 + mu0 / s0 ** 2
        base = 0.0 if dc is None else float(dc[ridx[i]])
        mean.append(base + num / prec)
        sd.append(np.sqrt(1.0 / prec))
    return np.array(mean), np.array(sd), None


FOLDS = 7


def fold_texts(d, k, folds=FOLDS):
    """Fold k, taken as every folds-th text in date order.

    Interleaving rather than blocking matters: a contiguous block would hold out
    an entire end of the date range at once, and the remaining anchors could not
    bracket it.  Interleaved folds keep anchors on both sides of every held-out
    text, which is the situation the Hebrew targets will actually be in.
    """
    return np.argsort(d["prior_mu"])[k::folds]


def run_fold(d, k, steps=24000, n_factor=6, out_json=None):
    """One fold, in its own process.

    Folds are run as separate processes rather than in a loop.  The in-loop
    version died silently after two folds with no traceback, which means it was
    killed rather than raised -- and a run that has to be restarted from scratch
    every time that happens is not a run.  Each fold now writes its own file, so
    a death costs one fold and the rest is resumable.
    """
    hold = fold_texts(d, k)
    mu, sd = DATA.mask_dates(d, hold)
    t0 = time.time()
    out = FIT.fit(d, mu, sd, steps=steps, date_lo=DATE_LO, date_hi=DATE_HI,
                  n_factor=n_factor)
    est, est_sd, _ = closed_form_dates(d, out, hold)
    rows = [dict(text=d["texts"][i], truth=float(d["prior_mu"][i]),
                 est=float(est[j]), sd=float(est_sd[j]),
                 err=float(est[j] - d["prior_mu"][i]),
                 genre=str(d["genre_of_text"][i]),
                 register=str(d["register"][i]),
                 atticizing=bool(d["atticizing"][i]), fold=k)
            for j, i in enumerate(hold)]
    e = np.array([r["err"] for r in rows])
    print(f"fold {k+1}/{FOLDS}  {len(hold)} texts  MAE {np.abs(e).mean():>5.0f} yr"
          f"   ({(time.time()-t0)/60:.0f} min)", flush=True)
    if out_json:
        json.dump(rows, open(out_json, "w"), indent=1)
    return rows


def collect(nf, folds=FOLDS):
    """Gather whatever folds have finished."""
    rows = []
    for k in range(folds):
        p = os.path.join(H, "results", f"holdout2_k{nf}_fold{k}.json")
        if os.path.exists(p):
            rows += json.load(open(p))
    return rows


def report(rows, d):
    err = np.array([r["err"] for r in rows])
    truth = np.array([r["truth"] for r in rows])
    est = np.array([r["est"] for r in rows])
    sd = np.array([r["sd"] for r in rows])

    print(f"\n{len(rows)} texts, each dated with its own prior removed")
    print(f"  MAE                        {np.abs(err).mean():>7.0f} yr")
    print(f"  median |err|               {np.median(np.abs(err)):>7.0f} yr")
    print(f"  bias                       {err.mean():>+7.0f} yr")
    print(f"  corr(est, truth)           {np.corrcoef(est, truth)[0,1]:>7.3f}")
    print(f"  slope of est on truth      "
          f"{np.polyfit(truth, est, 1)[0]:>7.2f}")
    print("model-free baselines on the same texts")
    print(f"  guess the corpus midpoint  "
          f"{np.abs(truth-0.5*(DATE_LO+DATE_HI)).mean():>7.0f} yr")
    print(f"  guess the anchor mean      {np.abs(truth-truth.mean()).mean():>7.0f} yr")
    print(f"\n  closed-form posterior SD: median {np.median(sd):.0f} yr")
    z = err / sd
    print(f"  |err|/SD: median {np.median(np.abs(z)):.1f} "
          f"-- calibrated would be about 0.7")
    if np.median(np.abs(z)) > 2:
        print("  the intervals are far too narrow; passages within a text are")
        print("  being counted as independent.  bootstrap.py, not this SD.")


if __name__ == "__main__":
    #   python holdout2.py <n_factor> <fold>   run one fold
    #   python holdout2.py <n_factor> report   summarize whatever has finished
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    nf = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    arg = sys.argv[2] if len(sys.argv) > 2 else "report"
    if arg == "report":
        rows = collect(nf)
        print(f"{len(rows)} of {d['n_text']} texts finished")
        if rows:
            report(rows, d)
    else:
        k = int(arg)
        p = os.path.join(H, "results", f"holdout2_k{nf}_fold{k}.json")
        if os.path.exists(p):
            print(f"fold {k} already done, skipping", flush=True)
        else:
            run_fold(d, k, n_factor=nf, out_json=p)
