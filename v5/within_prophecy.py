"""
The four ways of asking whether prophecy can be dated inside itself.

A table of these four rows was in the draft with no script behind it, and the
one figure that could be checked against a stored result did not match.  It is
redone here so that every cell has a command that produces it.

The four rows exist to answer one objection each.

  all books            17 books, one profile per book.  The headline.
  books with >=3       maybe the small books are noise.  Drop them.
  books with >=5       drop more.
  chunk-level          maybe book means throw away information.  Fit on all
                       160 passages instead, still scoring by book.

If recovery were being held down by sample size, the restricted rows would
improve.  If it were being held down by averaging, the chunk-level row would
improve.  The point of running all four is that neither happens, which removes
the two easiest explanations for the null and leaves the corpus itself.

Estimator and protocol are hebrew_probe.py's: leave-one-book-out, penalty
chosen inside each training fold.  The baseline is predicting the training
mean, which is what a model that has learned nothing about a text will do.
"""
import os
import json
import importlib.util as ilu
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(H, "results")


def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


HD = _load("hebrew_data")
DATA = _load("data")
WRL = _load("within_register_linear")


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def loo(M, y):
    pred = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.setdiff1d(np.arange(len(y)), [i])
        xm, ym = M[tr].mean(0), y[tr].mean()
        w, _ = WRL.ridge_dual(M[tr] - xm, y[tr] - ym)
        pred[i] = ym + (M[i] - xm) @ w
    return pred


def score(pred, y):
    return dict(n=int(len(y)),
                mae=float(np.abs(pred - y).mean()),
                baseline=float(np.abs(y - y.mean()).mean()),
                corr=float(np.corrcoef(pred, y)[0, 1]),
                rho=spearman(pred, y),
                slope=float(np.polyfit(y, pred, 1)[0]))


def loo_chunks(d, sel):
    """Fit on passages, score on books.

    The held-out book's passages are removed from training -- otherwise the
    other chunks of the same book leak it in, and the whole exercise measures
    nothing but how well a book predicts itself.
    """
    F = np.asarray(d["feat"], float)
    ti = np.asarray(d["text_idx"])
    y = np.asarray(d["prior_mu"], float)
    pred = np.zeros(len(sel))
    for k, i in enumerate(sel):
        tr = np.where(np.isin(ti, sel) & (ti != i))[0]
        te = np.where(ti == i)[0]
        xm, ym = F[tr].mean(0), y[ti[tr]].mean()
        w, _ = WRL.ridge_dual(F[tr] - xm, y[ti[tr]] - ym)
        pred[k] = ym + (F[te] - xm).mean(0) @ w
    return pred


if __name__ == "__main__":
    d = HD.load_hebrew(genres=("prophecy",), extra_units=())
    M, cnt = DATA.text_means(d)
    y = np.asarray(d["prior_mu"], float)
    gen = np.array([str(x) for x in d["genre_of_text"]])
    ok = np.where((gen == "prophecy") & ~np.isnan(y))[0]

    out = {}
    print(f"  {'subset':<26}{'n':>4}{'MAE':>6}{'base':>6}"
          f"{'corr':>8}{'rho':>8}{'slope':>7}")
    for label, sel in (("all prophecy books", ok),
                       ("books with >=3 chunks", ok[cnt[ok] >= 3]),
                       ("books with >=5 chunks", ok[cnt[ok] >= 5])):
        s = score(loo(M[sel], y[sel]), y[sel])
        out[label] = s
        print(f"  {label:<26}{s['n']:>4}{s['mae']:>6.0f}{s['baseline']:>6.0f}"
              f"{s['corr']:>+8.3f}{s['rho']:>+8.3f}{s['slope']:>+7.2f}")

    s = score(loo_chunks(d, ok), y[ok])
    out["chunk-level fit"] = s
    print(f"  {'chunk-level fit':<26}{s['n']:>4}{s['mae']:>6.0f}"
          f"{s['baseline']:>6.0f}{s['corr']:>+8.3f}{s['rho']:>+8.3f}"
          f"{s['slope']:>+7.2f}")
    print(f"\n  ({int(cnt[ok].sum())} passages across {len(ok)} books)")

    json.dump(out, open(os.path.join(RES, "within_prophecy.json"), "w"),
              indent=1)
    print("  wrote results/within_prophecy.json")
