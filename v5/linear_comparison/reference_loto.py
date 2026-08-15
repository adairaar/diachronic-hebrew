"""
A reference ceiling for held-out dating on Greek, computed without HBayes.

HBayes held out eight Greek texts with their priors removed and came back with a
mean absolute error of 249 years against 239 for guessing the corpus midpoint.
That number is either a fact about the corpus or a fact about my implementation,
and there is no way to tell from inside the model.  This file settles it from
outside: it collapses each text to its mean standardized feature profile and
runs an ordinary leave-one-text-out ridge regression of date on profile.  No
hierarchy, no factors, no priors, nothing that could hide a bug.

If this reference recovers Greek dates, HBayes is broken and the fix is mine to
find.  If it does not, then text-mean feature profiles do not carry recoverable
chronology in this corpus at this level of aggregation, and no amount of model
structure will conjure it.

Genre is handled two ways, because the answer differs and the difference is the
point: raw, and with each text's profile centred within its genre.
"""
import os
import importlib.util as ilu
import numpy as np

# one level down from the analysis tree; siblings resolve against the parent
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_s = ilu.spec_from_file_location("data", os.path.join(H, "data.py"))
DATA = ilu.module_from_spec(_s); _s.loader.exec_module(DATA)


def text_means(d):
    """Mean standardized profile per text, plus per-text passage counts."""
    n_t, n_f = d["n_text"], d["n_feat"]
    M = np.zeros((n_t, n_f))
    cnt = np.zeros(n_t)
    np.add.at(M, d["text_idx"], d["feat"])
    np.add.at(cnt, d["text_idx"], 1.0)
    return M / cnt[:, None], cnt


def ridge_loto(M, y, lams=np.logspace(-1, 6, 15)):
    """Leave-one-text-out ridge, lambda chosen inside each fold.

    Choosing lambda on the full data and then cross-validating would let the
    held-out text influence its own prediction, so lambda is selected by a
    second leave-one-out run over the training texts only.  With far more
    features than texts the dual form is used -- the kernel is n x n rather than
    p x p -- and the inner leave-one-out has the usual closed form,
    resid_j / (1 - H_jj), so the whole thing is exact and fast rather than
    approximated for speed.
    """
    n = len(y)
    pred = np.zeros(n)
    for i in range(n):
        tr = np.setdiff1d(np.arange(n), [i])
        A = M[tr] - M[tr].mean(0)
        ym = y[tr].mean()
        b = y[tr] - ym
        K = A @ A.T
        best, best_err = None, np.inf
        for lam in lams:
            Ki = np.linalg.inv(K + lam * np.eye(len(tr)))
            a = Ki @ b
            err = np.abs(a / np.diag(Ki)).mean()      # LOO residuals
            if err < best_err:
                best_err, best = err, lam
        a = np.linalg.solve(K + best * np.eye(len(tr)), b)
        pred[i] = ym + ((M[i] - M[tr].mean(0)) @ A.T) @ a
    return pred


def report(name, y, pred):
    mae = np.abs(pred - y).mean()
    r = np.corrcoef(pred, y)[0, 1]
    print(f"{name:<34}MAE {mae:>6.0f} yr   corr {r:>6.3f}")
    return mae, r


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    M, cnt = text_means(d)
    y = d["prior_mu"].astype(float)
    print(f"{d['n_text']} texts, {d['n_feat']} features, "
          f"dates {y.min():.0f} to {y.max():.0f}\n")

    print(f"{'baseline: predict the mean date':<34}"
          f"MAE {np.abs(y - y.mean()).mean():>6.0f} yr")
    print(f"{'baseline: predict the midpoint':<34}"
          f"MAE {np.abs(y - 0.5*(-600+500)).mean():>6.0f} yr\n")

    report("ridge on raw text means", y, ridge_loto(M, y))

    g = np.array([str(x) for x in d["genre_of_text"]])
    Mg = M.copy()
    for gg in np.unique(g):
        m = g == gg
        Mg[m] -= Mg[m].mean(0)
    report("ridge, profiles centred by genre", y, ridge_loto(Mg, y))

    nonatt = ~d["atticizing"]
    report("ridge, non-Atticizing texts only", y[nonatt],
           ridge_loto(M[nonatt], y[nonatt]))
