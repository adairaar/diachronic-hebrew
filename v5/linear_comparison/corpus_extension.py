"""
Does extending the corpus across a register boundary help date texts inside it?

The question comes from the Hebrew side.  The biblical corpus is small and its
temporal baseline is short, so the obvious remedy is to add Hebrew that lies
outside it: Qumran, Ben Sira, the Mishnah.  That material carries external dates
and stretches the baseline by centuries, which sounds like exactly what a
underpowered corpus needs.

The difficulty is that the material which extends the baseline is also the
material that differs in kind.  Mishnaic Hebrew is later *and* a different
register, so a model given both learns the corpus label, and reporting a
corpus's central date is not dating a text.  That much is already measured: the
register-centre rule on Greek gives MAE 77 years using no language at all.

But there is a better version of the proposal, and it is the one that has to be
tested.  Nobody suggests dating Isaiah by comparison with the Mishnah.  The hope
is that a wider baseline yields a better-estimated date direction, which is then
applied *inside* the biblical corpus.  Under that proposal the donor corpus is
not being dated, only used to sharpen beta.

Greek can answer this, because it has the same configuration with known dates.
Koine is 25 texts across 475 years, the closest structural analogue to biblical
prophecy at 17 books across 410.  Ancient Attic is 17 texts, earlier, and a
distinct register: a donor corpus that extends the baseline by roughly 280 years
across a register boundary, which is what the Mishnah would be for Hebrew.

So: hold out one Koine text, train with and without the donor, and score inside
Koine.  If the donor helps, extension works and the Hebrew remedy is available.
If it does not, the wider corpus dates corpora rather than texts, and the
biblical question stays where it was.

Three training conditions, because the naive form of the proposal is not the
strongest one:

    target-only      train on the other Koine texts.  The status quo.
    extended         add the donor register raw.  The naive form.
    extended-centred add the donor after centring each text's profile within
                     its own register.  The sophisticated form: it removes the
                     register offset that a model could otherwise exploit as a
                     corpus label, leaving only whatever shared date direction
                     the two registers have.

Scoring is always within the target register on held-out texts, so a condition
cannot win by sorting texts into registers.  The pooled score is reported
alongside as the quantity that *does* improve, which is the whole trap: adding
the donor makes the model look better while leaving the question unanswered.

Run in both directions, since which register is donor and which is target is
arbitrary and a one-directional result would be an artifact waiting to happen.
"""
import os
import importlib.util as ilu
import json
import numpy as np
from scipy.stats import spearmanr

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_here = os.path.dirname(os.path.abspath(__file__))


def _load(n):
    base = _here if os.path.exists(os.path.join(_here, n + ".py")) else H
    s = ilu.spec_from_file_location(n, os.path.join(base, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data")
REF = _load("reference_loto")

LAMS = np.logspace(-1, 6, 15)


def ridge_predict(Mtr, ytr, Mte, lams=LAMS):
    """Ridge fitted on (Mtr, ytr), applied to Mte.

    Lambda is chosen by exact leave-one-out *within the training set*, by the
    same dual-form identity used in reference_loto.ridge_loto, so the held-out
    text never influences the penalty that predicts it.
    """
    A = Mtr - Mtr.mean(0)
    ym = ytr.mean()
    b = ytr - ym
    K = A @ A.T
    best, best_err = None, np.inf
    for lam in lams:
        Ki = np.linalg.inv(K + lam * np.eye(len(ytr)))
        a = Ki @ b
        err = np.abs(a / np.diag(Ki)).mean()
        if err < best_err:
            best_err, best = err, lam
    a = np.linalg.solve(K + best * np.eye(len(ytr)), b)
    return ym + ((Mte - Mtr.mean(0)) @ A.T) @ a, best


CONDITIONS = ("target_only", "extended", "extended_centred", "donor_only")


def run(M, y, reg, target, donor):
    """Leave-one-text-out over the target register, four training conditions.

    Every quantity a condition uses is computed from training texts only.  In
    particular the register means used for centring exclude the held-out text,
    which matters: centring a register on a mean that contains the text being
    predicted leaks its profile into its own predictor.
    """
    ti = np.where(reg == target)[0]
    di = np.where(reg == donor)[0]
    yt = y[ti]

    res = {c: np.zeros(len(ti)) for c in CONDITIONS}
    for k, i in enumerate(ti):
        tr = np.setdiff1d(ti, [i])
        ext = np.concatenate([tr, di])

        p, _ = ridge_predict(M[tr], y[tr], M[i][None, :])
        res["target_only"][k] = p[0]

        p, _ = ridge_predict(M[ext], y[ext], M[i][None, :])
        res["extended"][k] = p[0]

        # Register-centred.  Both the profiles and the dates are centred within
        # register, so the model is asked for a deviation from a register's
        # central date rather than for an absolute date.  Centring the profiles
        # alone would strip the register offset out of X while leaving it in y,
        # which asks the regression to explain a bimodal target from features
        # that no longer contain the thing that makes it bimodal.
        mt, mdn = M[tr].mean(0), M[di].mean(0)
        yt_m, yd_m = y[tr].mean(), y[di].mean()
        Xc = np.vstack([M[tr] - mt, M[di] - mdn])
        yc = np.concatenate([y[tr] - yt_m, y[di] - yd_m])
        p, _ = ridge_predict(Xc, yc, (M[i] - mt)[None, :])
        res["extended_centred"][k] = yt_m + p[0]

        # Pure transfer: the date direction is estimated on the donor alone and
        # applied to the target.  This is the proposal in its strongest form --
        # the donor is never dated, only used to learn beta -- and the intercept
        # is recalibrated on the training target texts so that a constant offset
        # between registers is not counted as a failure.
        pt, _ = ridge_predict(M[di], y[di], np.vstack([M[tr], M[i][None, :]]))
        shift = y[tr].mean() - pt[:-1].mean()
        res["donor_only"][k] = pt[-1] + shift

    base = np.abs(yt - yt.mean()).mean()
    out = dict(target=target, donor=donor, n_target=len(ti), n_donor=len(di),
               span_target=float(yt.max() - yt.min()),
               span_extended=float(max(y[ti].max(), y[di].max())
                                   - min(y[ti].min(), y[di].min())),
               baseline=float(base), conditions={})
    for c, p in res.items():
        out["conditions"][c] = dict(
            mae=float(np.abs(p - yt).mean()),
            pearson=float(np.corrcoef(p, yt)[0, 1]),
            spearman=float(spearmanr(p, yt).statistic))
    return out


def pooled_apparent(M, y, reg, a, b):
    """What the extended corpus scores when both registers are also scored.

    This is the number a study would report.  It is not a within-corpus result
    and is included only to show the size of the gap between the two.
    """
    keep = np.where((reg == a) | (reg == b))[0]
    pred = REF.ridge_loto(M[keep], y[keep])
    yy = y[keep]
    return dict(n=len(keep), baseline=float(np.abs(yy - yy.mean()).mean()),
                mae=float(np.abs(pred - yy).mean()),
                pearson=float(np.corrcoef(pred, yy)[0, 1]))


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    M, _ = REF.text_means(d)
    y = d["prior_mu"].astype(float)
    reg = np.array([str(x) for x in d["register"]])

    # All ordered pairs among the three registers large enough to cross-
    # validate.  LXX has seven texts and is left out.  Running every pair rather
    # than the one that motivated the question is what lets the overlap pattern
    # below be read off the results instead of asserted.
    pairs = [("Koine", "ancient_Attic"), ("ancient_Attic", "Koine"),
             ("Koine", "Atticizing"), ("Atticizing", "Koine"),
             ("Atticizing", "ancient_Attic"), ("ancient_Attic", "Atticizing")]

    results = []
    for tgt, don in pairs:
        r = run(M, y, reg, tgt, don)
        r["pooled_apparent"] = pooled_apparent(M, y, reg, tgt, don)
        results.append(r)

        print(f"\ntarget {tgt} (n={r['n_target']}, span "
              f"{r['span_target']:.0f} yr)  +  donor {don} "
              f"(n={r['n_donor']}, extended span {r['span_extended']:.0f} yr)")
        print(f"  {'condition':<20}{'MAE':>8}{'vs base':>9}{'pearson':>9}"
              f"{'spearman':>10}")
        print(f"  {'(within-target baseline)':<20}{r['baseline']:>8.0f}")
        for c in CONDITIONS:
            v = r["conditions"][c]
            print(f"  {c:<20}{v['mae']:>8.0f}{v['mae'] - r['baseline']:>+9.0f}"
                  f"{v['pearson']:>9.3f}{v['spearman']:>10.3f}")
        pa = r["pooled_apparent"]
        print(f"  {'pooled, both regs':<20}{pa['mae']:>8.0f}"
              f"{pa['mae'] - pa['baseline']:>+9.0f}{pa['pearson']:>9.3f}"
              f"    <- what a study would report")

    dst = os.path.join(H, "results", "corpus_extension.json")
    json.dump(results, open(dst, "w"), indent=1)
    print(f"\nwrote {dst}")
