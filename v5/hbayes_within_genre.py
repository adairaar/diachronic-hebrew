"""
Within-genre recovery and archaizing displacement, on HBayes.

Two results in the paper have rested on the penalized linear estimator alone:
the Greek within-genre table of s3.1 and the archaizing displacements of s3.4.
That is the last place a referee can stand to argue the conclusions are a
property of the model class rather than of the corpora, so both are recomputed
here from the hierarchical model's own held-out estimates.

The estimates come from the seven-fold pass of holdout2.py, which dates all 63
Greek texts with each text's own prior removed.  Nothing is refitted here; this
file only scores what that pass produced, so it cannot disagree with the model
by accident.

Two scores, matching what the linear arm reports:

  within-genre   Spearman and Pearson of held-out estimate against true date,
                 computed inside each genre and each register separately.  A
                 pooled correlation would be dominated by the between-group
                 spread, which is the thing the whole paper says not to trust.
  displacement   for the Atticizing texts, how far the estimate falls from what
                 a non-archaizing text of the same true date would receive.  The
                 reference is the fitted line through the non-archaizing texts,
                 so "expected" means expected given the corpus's own tendency to
                 regress toward the middle, not given the true date.
"""
import os
import glob
import json

import numpy as np
from scipy.stats import spearmanr
import importlib.util as ilu

H = os.path.dirname(os.path.abspath(__file__))
MIN_N = 4


def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data")


def collect():
    """Held-out estimates from every finished fold, keyed by text."""
    est = {}
    for p in sorted(glob.glob(os.path.join(H, "results",
                                           "holdout2_k6_fold*.json"))):
        j = json.load(open(p))
        rows = j if isinstance(j, list) else j.get("rows", [])
        for r in rows:
            est[str(r["text"])] = float(r["est"])
    return est


def main():
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    texts = [str(t) for t in d["texts"]]
    y = d["prior_mu"].astype(float)
    gen = np.array([str(x) for x in d["genre_of_text"]])
    reg = np.array([str(x) for x in d["register"]])
    att = np.array([bool(x) for x in d["atticizing"]])

    est = collect()
    have = np.array([t in est for t in texts])
    e = np.array([est.get(t, np.nan) for t in texts])
    print(f"\n  {have.sum()} of {len(texts)} texts have a held-out estimate\n")

    out = {"within": {}, "displacement": {}}

    for label, lab in (("genre", gen), ("register", reg)):
        print(f"  within a single {label}")
        print(f"    {'group':<20}{'n':>4}{'MAE':>8}{'baseline':>10}"
              f"{'pearson':>9}{'spearman':>10}")
        for k in sorted(set(lab)):
            m = have & (lab == k)
            if m.sum() < MIN_N:
                print(f"    {k:<20}{m.sum():>4}   too few for a correlation")
                continue
            yy, ee = y[m], e[m]
            mae = float(np.abs(ee - yy).mean())
            base = float(np.abs(yy - yy.mean()).mean())
            pear = float(np.corrcoef(ee, yy)[0, 1])
            spear = float(spearmanr(ee, yy).statistic)
            print(f"    {k:<20}{m.sum():>4}{mae:>8.0f}{base:>10.0f}"
                  f"{pear:>9.3f}{spear:>10.3f}")
            out["within"].setdefault(label, {})[k] = dict(
                n=int(m.sum()), mae=mae, baseline=base, pearson=pear,
                spearman=spear)
        print()

    # Archaizing.  The reference line is fitted on the non-archaizing texts
    # only, so an Atticizer's displacement is measured against how this model
    # treats a genuine text of the same date -- including its shrinkage toward
    # the corpus mean, which would otherwise be counted as archaizing.
    ok = have & ~att
    a, b = np.polyfit(y[ok], e[ok], 1)
    disp = e - (a * y + b)
    m = have & att
    print(f"  archaizing displacement, {int(m.sum())} Atticizing texts")
    print(f"    reference line fitted on {int(ok.sum())} non-archaizing texts: "
          f"est = {a:.2f} * true {b:+.0f}")
    order = np.argsort(y)
    print(f"\n    {'text':<32}{'true':>7}{'est':>8}{'expected':>10}"
          f"{'displacement':>14}")
    for i in order:
        if not m[i]:
            continue
        print(f"    {texts[i][:31]:<32}{y[i]:>7.0f}{e[i]:>8.0f}"
              f"{a * y[i] + b:>10.0f}{disp[i]:>+14.0f}")
    med = float(np.median(disp[m]))
    earlier = int((disp[m] < 0).sum())
    print(f"\n    median displacement {med:+.0f} yr; "
          f"{earlier} of {int(m.sum())} dated earlier than expected")
    other = float(np.median(disp[ok]))
    print(f"    non-archaizing texts, for comparison: median {other:+.0f} yr")
    out["displacement"] = dict(
        median_atticizing=med, median_other=other,
        n_atticizing=int(m.sum()), n_earlier=earlier,
        reference_slope=float(a), reference_intercept=float(b),
        per_text={texts[i]: float(disp[i]) for i in range(len(texts))
                  if m[i]})

    dst = os.path.join(H, "results", "hbayes_within_genre.json")
    json.dump(out, open(dst, "w"), indent=1)
    print(f"\n  wrote {dst}\n")


if __name__ == "__main__":
    main()
