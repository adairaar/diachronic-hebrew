"""
Archaizing detection, second attempt, after the first one mostly failed.

The first design (archaize.py) assumed that conscious imitation reaches the
features a grammarian can name -- morphosyntax, vocabulary -- and not the
character n-grams and bigrams beneath the threshold of description.  Delta =
date(texture) - date(grammar) should then be large and positive for the
Atticizers.  It was positive, median +70 years against +5 for everyone else, but
the separation was AUC 0.650: barely better than a coin.

The per-text output says why, and the reason is worth keeping.  The texture
channel was fooled too.  Arrian, writing about 145 CE, is dated -188 by texture;
Cassius Dio, 220 CE, is dated -161; Libanius, 360 CE, is dated -42.  Character
trigrams and word bigrams are not an independent layer of the language -- they
are downstream of the words and endings the Atticizer was taught to choose.
Imitate the morphology and the lexicon and the trigram distribution follows,
whether or not anyone intended it.  So "unpoliced" cannot be operationalized as
"not nameable".

What survives from that failure is the observation in the per-text table: the
three channels disagree with each other far more for the Atticizers than for
anyone else.  Dionysius on Thucydides gives -241, -25, +237 across grammar,
lexicon and texture; a 478-year spread from one text.  Genuine texts, early or
late, tend to agree with themselves.  That suggests the detectable signature of
archaizing is not a signed shift in one channel but incoherence -- the text does
not have a single date that all of its evidence supports, which is what a
composite of imitated and native language should look like.

This file tests that and three other candidates against the known answer, and
reports the AUCs whatever they are.

  channel_gap    signed, the original: texture minus grammar
  incoherence    unsigned spread across the three channel dates
  dispersion     spread of per-passage dates within the text
  misfit         how badly the text's profile fits ANY single date

The evaluation is the 14 known Atticizers against the 49 texts that were not
trying to sound old, with every statistic computed out of sample.
"""
import os
import json
import importlib.util as ilu
import numpy as np

# This file was moved into linear_comparison/ when the ridge estimator was
# separated from the HBayes pipeline, so siblings now resolve either here or in
# the parent tree depending on which side of that split they ended up on.
_here = os.path.dirname(os.path.abspath(__file__))
H = os.path.dirname(_here)


def _load(n):
    base = _here if os.path.exists(os.path.join(_here, n + ".py")) else H
    s = ilu.spec_from_file_location(n, os.path.join(base, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data")
REF = _load("reference_loto")
ARCH = _load("archaize")


def ridge_weights(Mtr, ytr, lams=np.logspace(-1, 6, 15)):
    """Return (offset, mean profile, dual coefficients, training matrix)."""
    xm, ym = Mtr.mean(0), ytr.mean()
    A, b = Mtr - xm, ytr - ym
    K = A @ A.T
    best, best_err = None, np.inf
    for lam in lams:
        Ki = np.linalg.inv(K + lam * np.eye(len(ytr)))
        err = np.abs((Ki @ b) / np.diag(Ki)).mean()
        if err < best_err:
            best_err, best = err, lam
    a = np.linalg.solve(K + best * np.eye(len(ytr)), b)
    return ym, xm, A.T @ a          # primal weight vector, p-dim


def apply_w(M, ym, xm, w):
    return ym + (M - xm) @ w


def stats_for(d, M, y, train, target, cols):
    """All four statistics for `target`, from models trained on `train` only."""
    # per-channel weights
    ch = {}
    for c, ix in cols.items():
        ym, xm, w = ridge_weights(M[np.ix_(train, ix)], y[train])
        ch[c] = (ym, xm, w, ix)

    chan_date = np.stack([apply_w(M[np.ix_(target, ix)], ym, xm, w)
                          for c, (ym, xm, w, ix) in ch.items()])      # (3, n)
    names = list(ch)
    gap = (chan_date[names.index("texture")]
           - chan_date[names.index("grammar")])
    incoherence = chan_date.max(0) - chan_date.min(0)

    # per-passage dates, full feature set, for within-text dispersion
    ym, xm, w = ridge_weights(M[train], y[train])
    P = d["feat"]
    pd_all = apply_w(P, ym, xm, w)
    disp = np.array([pd_all[d["text_idx"] == i].std() for i in target])

    # misfit: residual of the text profile after its best single date
    #   profile ~= mu(date); use the training texts to build mu(date) by
    #   projecting onto the ridge direction and measuring what is left over
    wn = w / np.sqrt((w ** 2).sum())
    Mtr_c = M[train] - M[train].mean(0)
    proj = np.outer(Mtr_c @ wn, wn)
    resid_tr = np.linalg.norm(Mtr_c - proj, axis=1)
    Mt_c = M[target] - M[train].mean(0)
    misfit = (np.linalg.norm(Mt_c - np.outer(Mt_c @ wn, wn), axis=1)
              / np.median(resid_tr))

    return dict(channel_gap=gap, incoherence=incoherence,
                dispersion=disp, misfit=misfit,
                chan_date=chan_date, chan_names=names)


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    M, _ = REF.text_means(d)
    y = d["prior_mu"].astype(float)
    att = d["atticizing"]
    train = np.where(~att)[0]
    test = np.where(att)[0]
    cols = ARCH.channels(d["feature_names"])

    # Atticizers: trained on all 49 non-Atticizing texts
    S_att = stats_for(d, M, y, train, test, cols)
    # non-Atticizers: leave-one-out, so no text contributes to its own statistic
    S_tr = {k: np.zeros(len(train)) for k in
            ("channel_gap", "incoherence", "dispersion", "misfit")}
    for j in range(len(train)):
        tr = np.delete(train, j)
        s = stats_for(d, M, y, tr, train[[j]], cols)
        for k in S_tr:
            S_tr[k][j] = s[k][0]

    print(f"{len(test)} known Atticizers vs {len(train)} texts that were not "
          f"trying to sound old\n")
    print(f"{'statistic':<16}{'Atticizers':>22}{'others':>22}{'AUC':>7}")
    for k in ("channel_gap", "incoherence", "dispersion", "misfit"):
        a, b = S_att[k], S_tr[k]
        print(f"{k:<16}"
              f"{f'{np.median(a):+.0f}  [{np.percentile(a,25):+.0f},{np.percentile(a,75):+.0f}]':>22}"
              f"{f'{np.median(b):+.0f}  [{np.percentile(b,25):+.0f},{np.percentile(b,75):+.0f}]':>22}"
              f"{ARCH.auc(a, b):>7.3f}")

    print("\nan AUC of 0.5 is a coin; 1.0 is perfect separation")
    json.dump({k: dict(atticizing=list(map(float, S_att[k])),
                       others=list(map(float, S_tr[k])),
                       auc=float(ARCH.auc(S_att[k], S_tr[k])))
               for k in S_tr},
              open(os.path.join(H, "results", "archaize_stats.json"), "w"),
              indent=1)
