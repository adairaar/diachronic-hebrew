"""
Where do the between-register contrasts go, and does it matter?

Diagnosis first, so the experiment is legible.  The model's date axis beta
recovers within-Koine chronology at rho 0.04, while a direction fitted from the
Koine texts themselves recovers it at 0.36 out of sample.  The chronological
signal inside a register exists and beta is not using it.  beta is instead
carrying the contrasts BETWEEN registers -- classical Attic, Koine, LXX,
Atticizing -- which are separated in time, so the model scores respectably by
sorting texts into era clusters and reporting the cluster's centre of mass.

That is my doing.  I projected genre and register off beta so they could not
"steal" date signal, which sounded protective and had the opposite effect: the
date-aligned differences between registers then had nowhere to go except beta.
Letting delta absorb them freely is what leaves beta with only within-register
variation.

Four variants, one change at a time, because the last time I bundled two changes
the result was uninterpretable:

  A  ortho, no register term       the original baseline (fold 0 MAE 228)
  B  ortho, register term          both projected off beta (fold 0 MAE 335)
  C  free,  register term          delta and gamma absorb freely -- the test
  D  free,  no register term       genre free, no register; isolates delta

Two numbers decide it, and the second matters more than the first.  Held-out MAE
says whether the change costs accuracy.  beta's within-Koine projection says
whether the model has started dating rather than clustering -- and if C trades
some MAE for a beta that tracks time inside a register, that is the better model
even though the headline number is worse, because the Hebrew registers are the
thing under dispute rather than a convenient proxy for era.

A beta that collapses to nothing under C is also an answer, and a decisive one:
it would mean every apparent chronological signal in this corpus is
between-register contrast, and that dating Hebrew this way cannot work.
"""
import os
import sys
import json
import time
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
FIT = _load("fit")
HO = _load("holdout2")

VARIANTS = {"A": dict(ortho=True,  reg=False, center=False),
            "B": dict(ortho=True,  reg=True,  center=False),
            "C": dict(ortho=False, reg=True,  center=False),
            "D": dict(ortho=False, reg=False, center=False),
            # E is the within-register design.  The date term sees each text's
            # deviation from its register's central date, so beta cannot be
            # estimated from between-register contrasts at all.  delta carries
            # the register mean profile; the register's central date comes back
            # in explicitly when the estimate is assembled.
            "E": dict(ortho=False, reg=True,  center=True),
            # F is E with beta taken out of the shrinkage regime.  E failed at
            # within-register ordering (-0.364) and the likely reason is that
            # the half-Cauchy lets beta collapse when the within-register signal
            # is weak.  F fixes tau_beta so it cannot.
            "F": dict(ortho=False, reg=True,  center=True, tau=0.10)}


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def run(d, v, fold, steps=12000):
    cfg = VARIANTS[v]
    dd = dict(d)
    if not cfg["reg"]:
        # one register level for everyone == no register term
        dd["reg_idx"] = np.zeros_like(d["reg_idx"])
        dd["reg_of_text"] = np.zeros_like(d["reg_of_text"])
        dd["n_reg"] = 1
    hold = HO.fold_texts(dd, fold)
    mu, sd = DATA.mask_dates(dd, hold)
    dc = None
    if cfg["center"]:
        # Central date per register, from the ANCHORED texts of that register
        # only.  A held-out text must not contribute to the centre it will be
        # measured against.
        dc = np.array([np.nanmean(mu[dd["reg_of_text"] == r])
                       for r in range(dd["n_reg"])])
    out = FIT.fit(dd, mu, sd, steps=steps, date_lo=HO.DATE_LO,
                  date_hi=HO.DATE_HI, n_factor=6, ortho=cfg["ortho"],
                  date_center=dc, tau_beta_fixed=cfg.get("tau"))
    est, _, _ = HO.closed_form_dates(dd, out, hold)
    truth = d["prior_mu"][hold].astype(float)
    reg = d["reg_of_text"][hold]
    return dict(variant=v, fold=fold, reg=[int(x) for x in reg],
                mae=float(np.abs(est - truth).mean()),
                corr=float(np.corrcoef(est, truth)[0, 1]),
                beta=[float(x) for x in out["beta"]],
                texts=[d["texts"][i] for i in hold],
                est=[float(x) for x in est],
                truth=[float(x) for x in truth])


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    arg = sys.argv[1]

    if arg == "report":
        M, _ = DATA.text_means(d)
        dates = d["prior_mu"].astype(float)
        koine = np.array([str(x) for x in d["register"]]) == "Koine"
        print(f"{'variant':<10}{'folds':>6}{'MAE':>7}{'corr':>8}"
              f"{'|beta|':>9}{'beta within Koine':>20}{'within-reg rho':>16}")
        print(f"{'':<10}{'':>6}{'':>7}{'':>8}{'':>9}{'(ceiling ~0.36)':>20}"
              f"{'(the real test)':>16}")
        # Central dates from all anchors, only for scoring the within-register
        # question: does the estimate order texts correctly INSIDE a register,
        # or is it only reproducing which register the text belongs to?
        base = np.array([dates[d["reg_of_text"] == r].mean()
                         for r in range(d["n_reg"])])
        for v in "ABCDEF":
            got = [json.load(open(os.path.join(RES, f"var_{v}_f{k}.json")))
                   for k in (0, 1)
                   if os.path.exists(os.path.join(RES, f"var_{v}_f{k}.json"))]
            if not got:
                continue
            mae = np.mean([g["mae"] for g in got])
            cor = np.mean([g["corr"] for g in got])
            b = np.mean([g["beta"] for g in got], axis=0)
            rho = spearman(M[koine] @ b, dates[koine])
            e = np.concatenate([g["est"] for g in got])
            t = np.concatenate([g["truth"] for g in got])
            # A-D were written before the register index was recorded; recover
            # it from the text names rather than re-running them.
            ti = {t: i for i, t in enumerate(d["texts"])}
            rr = np.concatenate([
                g["reg"] if "reg" in g
                else [int(d["reg_of_text"][ti[t]]) for t in g["texts"]]
                for g in got])
            wr = spearman(e - base[rr], t - base[rr])
            print(f"{v:<10}{len(got):>6}{mae:>7.0f}{cor:>8.3f}"
                  f"{np.linalg.norm(b):>9.2f}{rho:>20.3f}{wr:>16.3f}")
        raise SystemExit

    v, fold = arg, int(sys.argv[2])
    p = os.path.join(RES, f"var_{v}_f{fold}.json")
    if os.path.exists(p):
        print(f"{v} fold {fold} already done")
    else:
        t = time.time()
        r = run(d, v, fold)
        json.dump(r, open(p, "w"))
        print(f"{v} fold {fold}: MAE {r['mae']:.0f}  corr {r['corr']:+.3f}  "
              f"({(time.time()-t)/60:.0f} min)", flush=True)
