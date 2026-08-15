"""
Archaizing detection, tested where the answer is known.

The problem this has to solve is the one that makes the Song of the Sea hard: a
text can look old because it is old, or because someone wrote it to look old.
A dating model that cannot tell those apart is not measuring age. Greek is the
place to find out whether they can be told apart, because it contains fourteen
texts that are known to have archaized deliberately -- the Second Sophistic
Atticizers, writing between roughly 20 BCE and 360 CE in conscious imitation of
Attic prose four to seven centuries older -- and their real dates are secure.

The detector rests on a fact about how archaizing was actually done. Atticism
was a taught discipline with an explicit curriculum: Phrynichus and Moeris wrote
lists of words to use and words to avoid, and the handbooks prescribed
particular constructions -- the optative, the infinitive where Koine used hina,
-tt- for -ss-. What was taught was what could be named. Nobody was taught to
control the frequency of their character trigrams, and nobody could have been:
the distribution is not perceptible and there was no vocabulary for describing
it. So an archaizer's language should split. The features a grammarian could
name should point to the imitated period; the ones below the threshold of
description should point to when the author actually lived.

That gives three channels, defined by what kind of thing a feature is, with no
reference to any text's date or register -- so nothing about which texts are
Atticizing enters the definition:

  grammar   the 28 named morphosyntactic rates: optative, infinitive, hina,
            hoti, particles, -tt-/-ss-, ou/me, sentence length.  Explicitly
            prescribed.
  lexicon   250 word frequencies.  The Atticist lexica are word lists; this is
            precisely what they policed.
  texture   470 character 3- and 4-grams and word bigrams.  Not nameable, not
            teachable, not policed.

Each channel dates each text on its own.  The archaizing statistic is

    Delta  =  date(texture)  -  date(grammar)

positive when the policed channel claims the text is older than its texture
says.  The Atticizers should show large positive Delta.  The Koine and
Septuagint texts, who were not trying to sound old, should not.

Everything is trained on the 49 non-Atticizing texts only.  The Atticizers are
never in any training set, so their Delta is a genuine out-of-sample prediction,
and the null distribution of Delta comes from leave-one-text-out on the 49.
"""
import os
import json
import importlib.util as ilu
import numpy as np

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

GRAMMAR_PREFIXES = ("w_", "c3_", "c4_", "bg_")     # everything NOT named


def channels(feature_names):
    """Split feature indices into grammar / lexicon / texture.

    The split is by feature type alone.  It uses no date, no register, and no
    knowledge of which texts archaize, which is what keeps the test honest.
    """
    idx = {"grammar": [], "lexicon": [], "texture": []}
    for i, f in enumerate(feature_names):
        if f.startswith("w_"):
            idx["lexicon"].append(i)
        elif f.startswith(("c3_", "c4_", "bg_")):
            idx["texture"].append(i)
        else:
            idx["grammar"].append(i)
    return {k: np.array(v) for k, v in idx.items()}


def _fit_predict(Mtr, ytr, Mte, lams=np.logspace(-1, 6, 15)):
    """Ridge trained on (Mtr, ytr), lambda by leave-one-out inside training."""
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
    return ym + ((Mte - xm) @ A.T) @ a


def channel_dates(M, y, train, test, cols):
    """Date every text in `test` from a model trained on `train`, per channel."""
    return {c: _fit_predict(M[np.ix_(train, ix)], y[train], M[np.ix_(test, ix)])
            for c, ix in cols.items()}


def channel_dates_loto(M, y, train, cols):
    """Leave-one-text-out dates for the training texts, per channel.

    Needed because the null distribution of Delta has to be built from texts
    that did not see themselves, or it is not a null.
    """
    out = {c: np.zeros(len(train)) for c in cols}
    for j in range(len(train)):
        tr = np.delete(train, j)
        te = train[[j]]
        for c, v in channel_dates(M, y, tr, te, cols).items():
            out[c][j] = v[0]
    return out


def auc(pos, neg):
    """Probability that a random positive outranks a random negative."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return (gt + 0.5 * eq) / (len(pos) * len(neg))


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    M, _ = REF.text_means(d)
    y = d["prior_mu"].astype(float)
    att = d["atticizing"]
    train = np.where(~att)[0]
    test = np.where(att)[0]
    cols = channels(d["feature_names"])

    print(f"{len(train)} non-Atticizing texts train the channels; "
          f"{len(test)} Atticizers are held out entirely")
    print("channel sizes: " +
          ", ".join(f"{k} {len(v)}" for k, v in cols.items()))

    # --- can each channel date at all? --------------------------------
    loto = channel_dates_loto(M, y, train, cols)
    print(f"\nleave-one-text-out on the {len(train)} training texts")
    print(f"{'channel':<12}{'MAE':>7}{'corr':>8}")
    base = np.abs(y[train] - y[train].mean()).mean()
    print(f"{'(baseline)':<12}{base:>7.0f}{'':>8}")
    for c in cols:
        print(f"{c:<12}{np.abs(loto[c]-y[train]).mean():>7.0f}"
              f"{np.corrcoef(loto[c], y[train])[0,1]:>8.3f}")

    # --- the archaizing statistic --------------------------------------
    pred = channel_dates(M, y, train, test, cols)
    delta_att = pred["texture"] - pred["grammar"]
    delta_tr = loto["texture"] - loto["grammar"]

    print(f"\nDelta = date(texture) - date(grammar), in years")
    print(f"{'group':<26}{'n':>4}{'median':>9}{'mean':>9}{'IQR':>18}")
    for name, v in (("Atticizing (held out)", delta_att),
                    ("non-Atticizing (LOTO)", delta_tr)):
        q1, q3 = np.percentile(v, [25, 75])
        print(f"{name:<26}{len(v):>4}{np.median(v):>+9.0f}{v.mean():>+9.0f}"
              f"{f'{q1:+.0f} to {q3:+.0f}':>18}")
    print(f"\nAUC separating Atticizers from the rest: "
          f"{auc(delta_att, delta_tr):.3f}")

    # --- per text -------------------------------------------------------
    print(f"\n{'Atticizing text':<30}{'true':>6}{'grammar':>9}{'lexicon':>9}"
          f"{'texture':>9}{'Delta':>8}")
    for k, i in enumerate(test):
        print(f"{d['texts'][i][:29]:<30}{y[i]:>6.0f}"
              f"{pred['grammar'][k]:>9.0f}{pred['lexicon'][k]:>9.0f}"
              f"{pred['texture'][k]:>9.0f}{delta_att[k]:>+8.0f}")

    rows = dict(
        atticizing=[dict(text=d["texts"][i], true=float(y[i]),
                         grammar=float(pred["grammar"][k]),
                         lexicon=float(pred["lexicon"][k]),
                         texture=float(pred["texture"][k]),
                         delta=float(delta_att[k]))
                    for k, i in enumerate(test)],
        training=[dict(text=d["texts"][i], true=float(y[i]),
                       grammar=float(loto["grammar"][j]),
                       lexicon=float(loto["lexicon"][j]),
                       texture=float(loto["texture"][j]),
                       delta=float(delta_tr[j]))
                  for j, i in enumerate(train)],
        auc=float(auc(delta_att, delta_tr)))
    os.makedirs(os.path.join(H, "results"), exist_ok=True)
    json.dump(rows, open(os.path.join(H, "results", "archaize_greek.json"), "w"),
              indent=1)
