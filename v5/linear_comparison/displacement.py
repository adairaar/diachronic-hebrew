"""
How many years does deliberate archaizing move a linguistic date estimate?

This is the question that actually bears on the Song of the Sea, and it is
answerable here because Greek contains fourteen texts written between 20 BCE and
360 CE by authors who were consciously imitating prose four to seven centuries
older, and whose real dates are known.  Whatever the model does to them is what
archaizing does to the method.

Detection turned out to be hard -- see archaize2.py, where four internal
signatures of archaizing were tested and three of them ran below chance.
Measurement is easier and more useful.  If archaizing displaces an estimate by a
knowable amount, that amount is a correction, or at minimum a term in the error
budget of any date assigned to a text that might be imitating an older register.

The comparison has to be against contemporaries, not against the corpus mean.
Every regression estimate is shrunk toward the training mean, so a text from 360
CE will be dated too early whether or not it archaizes, and the Atticizers are
concentrated in the later half of the corpus.  Reading their raw errors as
archaizing would be reading regression to the mean as a finding.  So the
shrinkage is estimated from the 49 texts that were not trying to sound old, and
the archaizing displacement is what is left after subtracting it.

Uncertainty comes from a bootstrap over texts, not from a formula.
"""
import os
import json
import importlib.util as ilu
import numpy as np

# This file lives one level down from the analysis tree; sibling
# modules resolve against the parent, not against this directory.
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(n):
    # Some siblings live beside this file (reference_loto) and some in the
    # parent tree (data, archaize2), so try here first and fall back.
    here = os.path.dirname(os.path.abspath(__file__))
    base = here if os.path.exists(os.path.join(here, n + ".py")) else H
    s = ilu.spec_from_file_location(n, os.path.join(base, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data")
REF = _load("reference_loto")
ARCH2 = _load("archaize2")


def predictions(M, y, train, test):
    """LOTO predictions for `train`, out-of-sample predictions for `test`."""
    p_tr = REF.ridge_loto(M[train], y[train])
    ym, xm, w = ARCH2.ridge_weights(M[train], y[train])
    p_te = ARCH2.apply_w(M[test], ym, xm, w)
    return p_tr, p_te


def displacement(y_tr, p_tr, y_te, p_te):
    """Archaizing displacement, in years, net of shrinkage.

    Fit  pred = a + b * true  on the texts that did not archaize; b < 1 is the
    shrinkage.  The displacement for an archaizing text is its prediction minus
    what that line says a non-archaizing text of the same date would have got.
    """
    b, a = np.polyfit(y_tr, p_tr, 1)
    expected = a + b * y_te
    return p_te - expected, (a, b)


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    M, _ = REF.text_means(d)
    y = d["prior_mu"].astype(float)
    att = d["atticizing"]
    train, test = np.where(~att)[0], np.where(att)[0]

    p_tr, p_te = predictions(M, y, train, test)
    disp, (a, b) = displacement(y[train], p_tr, y[test], p_te)

    print(f"shrinkage line from the {len(train)} non-archaizing texts: "
          f"pred = {a:+.0f} + {b:.2f} * true")
    print(f"  a slope of {b:.2f} means a text {100} years later than the "
          f"training mean is dated only {100*b:.0f} years later\n")

    print(f"{'text':<30}{'true':>6}{'pred':>7}{'expected':>10}"
          f"{'displacement':>14}")
    for k, i in enumerate(test):
        print(f"{d['texts'][i][:29]:<30}{y[i]:>6.0f}{p_te[k]:>7.0f}"
              f"{a + b*y[i]:>10.0f}{disp[k]:>+14.0f}")

    # bootstrap over texts, resampling both groups
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(400):
        tr = rng.choice(train, len(train), replace=True)
        te = rng.choice(test, len(test), replace=True)
        if len(np.unique(tr)) < 10:
            continue
        try:
            q_tr = REF.ridge_loto(M[tr], y[tr])
            ym, xm, w = ARCH2.ridge_weights(M[tr], y[tr])
            q_te = ARCH2.apply_w(M[te], ym, xm, w)
            dd, _ = displacement(y[tr], q_tr, y[te], q_te)
            boots.append(np.median(dd))
        except np.linalg.LinAlgError:
            continue
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])

    print(f"\nmedian archaizing displacement {np.median(disp):+.0f} years "
          f"(95% bootstrap interval {lo:+.0f} to {hi:+.0f}, {len(boots)} resamples)")
    neg = int((disp < 0).sum())
    print(f"{neg} of {len(disp)} Atticizers are dated earlier than a "
          f"non-archaizing contemporary would be")

    # the same statistic for the non-archaizing texts, as a sanity check:
    # by construction their displacements centre on zero
    d_tr, _ = displacement(y[train], p_tr, y[train], p_tr)
    print(f"\nfor comparison, the 49 non-archaizing texts: median "
          f"{np.median(d_tr):+.0f} years, "
          f"IQR {np.percentile(d_tr,25):+.0f} to {np.percentile(d_tr,75):+.0f}")

    json.dump(dict(
        shrink_intercept=float(a), shrink_slope=float(b),
        texts=[dict(text=d["texts"][i], true=float(y[i]), pred=float(p_te[k]),
                    displacement=float(disp[k])) for k, i in enumerate(test)],
        median=float(np.median(disp)), ci=[float(lo), float(hi)],
        control_median=float(np.median(d_tr)),
        control_iqr=[float(np.percentile(d_tr, 25)),
                     float(np.percentile(d_tr, 75))]),
        open(os.path.join(H, "results", "displacement_greek.json"), "w"),
        indent=1)
