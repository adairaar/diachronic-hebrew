"""
How much of the Hebrew result survives if we only trust the secure dates?

The objection this exists to answer is the one a referee will raise first: that
our anchors are themselves literary-critical judgments, so a null result on them
reproduces the circularity the paper attacks.  The answer cannot be an argument.
It has to be the same analysis run again on progressively more secure subsets of
the anchors, with the numbers reported wherever they fall.

Two tierings are computed, because either one alone is arguable.

  semantic   assigned here, by what the date actually rests on.  Stated in full
             below so that a reader who disagrees with a placement can see
             exactly which book to move and re-run.
  sigma      purely mechanical, using the manifest's own per-text sigma.  The
             manifest was built under the rule that sigma was widened roughly
             twofold for any text dated on literary-critical rather than
             synchronistic grounds, so sigma is already a record of the
             manifest-builder's confidence, recorded before any of this analysis
             was run.

If the two tierings disagree, that is worth knowing.  If they agree, the result
does not depend on our judgment about any individual book.

The expected outcome is not a p-value.  It is that the securely anchored corpus
is far too small to fit at all, which is a stronger statement of the paper's
thesis than the full-corpus null: the question is not that we looked and found
nothing, but that the evidence needed to look does not exist.  Where n is too
small to support leave-one-out estimation the script says so and reports the
detection rate the fitted Hebrew power curve gives at that n, which is the
quantity that actually matters.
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
PC = _load("power_curve")

# ---------------------------------------------------------------------------
# The tiering, by what fixes each book's date.
#
# An earlier version of this script separated "external synchronism" from
# "superscription" and put Amos, Hosea, Micah, Isaiah 1-39 and Zephaniah in the
# weaker class.  That distinction was wrong and is withdrawn.  The regnal
# chronology of Israel and Judah is itself fixed by Assyrian and Babylonian
# records -- Qarqar 853, Jehu's tribute 841, Sennacherib before Jerusalem 701,
# the deportation of 597, the fall of Jerusalem 586 -- so a text that names
# Uzziah and Jeroboam II is anchored to an absolute chronology by exactly the
# same kind of evidence that anchors Ezekiel's regnal dates to the Babylonian
# chronicle.  Treating one as external and the other as internal counted the
# same fact twice.
#
#   1a  a datable setting given by narrative or dated oracle inside the book.
#       Isaiah 1-39 belongs here on ch. 7 (Ahaz) and chs. 36-39 (Hezekiah and
#       Sennacherib, 701 by Assyrian record), not on its superscription.
#   1b  a datable setting given by the superscription alone.  Separated from 1a
#       only so that a reader who holds superscriptions to be editorial can see
#       what that position costs; it is not a claim that these dates are weaker.
#   2   a datable event presupposed but not named.
#   3   dated by vocabulary, presumed setting or redactional argument, with no
#       datable event or person in view.
# ---------------------------------------------------------------------------
TIER = {
    "Isaiah_1":     ("1a", "Ahaz (ch. 7); Hezekiah and Sennacherib (chs. 36-39)"),
    "Jer_oracle":   ("1a", "regnal years of Josiah, Jehoiakim, Zedekiah"),
    "Ezekiel":      ("1a", "13 dated oracles vs the Babylonian chronicle"),
    "Haggai":       ("1a", "explicit Darius year-2 date"),
    "Zechariah_1":  ("1a", "explicit Darius regnal dates"),
    "Isaiah_2":     ("1a", "Cyrus named (44:28, 45:1)"),
    "Daniel":       ("1a", "Maccabean crisis, externally dated"),

    "Amos":         ("1b", "Uzziah/Jeroboam II synchronism, superscription"),
    "Hosea":        ("1b", "Judahite and Israelite kings, superscription"),
    "Micah":        ("1b", "Jotham/Ahaz/Hezekiah, superscription"),
    "Zephaniah":    ("1b", "Josiah, superscription"),

    "Nahum":        ("2", "presupposes Nineveh still standing (pre-612)"),
    "Habakkuk":     ("2", "Neo-Babylonian rise presupposed"),
    "Lamentations": ("2", "post-586 destruction lament"),
    "Obadiah":      ("2", "Edom oracle presupposes the 586 sack"),
    "Malachi":      ("2", "second-temple cult presupposed"),

    "Joel":         ("3", "no king; Greeks named"),
    "Isaiah_3":     ("3", "post-460 on redactional argument"),
    "Zechariah_2":  ("3", "Greek-period allusions"),
    "Ecclesiastes": ("3", "Persian loanwords, Grecisms"),
    "Jonah":        ("3", "Aramaisms; late didactic narrative"),
    "Ezra":         ("3", "late-Persian to early-Hellenistic final form"),
    "Nehemiah":     ("3", "late-Persian to early-Hellenistic final form"),
    "Esther":       ("3", "Persian loanwords"),
    "Chronicles":   ("3", "genealogy depth"),
}

TIER_SETS = [
    (("1a",),                 "1a  in-book dated setting"),
    (("1a", "1b"),            "1a+1b  incl. superscription"),
    (("1a", "1b", "2"),       "+2  incl. presupposed event"),
    (("1a", "1b", "2", "3"),  "all anchors (published §4.1)"),
]

SIGMA_CUTS = [20, 30, 50, 1000]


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


def hebrew_power_at(n):
    """Detection rate for a Greek-sized effect at corpus size n.

    Read off the logistic curve already fitted to the measured Hebrew trials,
    so this is the paper's own power curve rather than a new claim.  Below the
    measured range (n = 8) it is an extrapolation and is marked as one.
    """
    ns, outs = [], []
    import glob
    for p in sorted(glob.glob(os.path.join(RES, "power", "hebrew_n*.json"))):
        j = json.load(open(p))
        ns.append(j["n"]); outs.append(np.array(j["outcomes"]))
    x = np.concatenate([np.full(len(o), np.log(nn)) for nn, o in zip(ns, outs)])
    y = np.concatenate(outs).astype(float)
    a, b = PC.glm(x, y)
    return float(1 / (1 + np.exp(-(a + b * np.log(n))))), min(ns)


def permutation_p(M, y, corr, reps=300, seed=0):
    """How often does shuffling the dates do at least this well?

    Restricting to better-dated books shrinks n, and a correlation computed on
    ten or thirteen points wanders a long way on its own.  Without this, a
    positive correlation in a restricted tier would be reported as a hint of
    signal when it is the expected behaviour of a small sample.  The dates are
    permuted among exactly the books in the set, so the null holds the corpus,
    the features and the estimator fixed and destroys only the pairing.
    """
    rng = np.random.default_rng(seed)
    null = np.empty(reps)
    for i in range(reps):
        ys = rng.permutation(y)
        p = loo(M, ys)
        null[i] = np.corrcoef(p, ys)[0, 1]
    return float((null >= corr).mean()), float(np.percentile(null, 95))


def run(label, sel, M, y, out, perms=300):
    """Fit if there is enough to fit; say so plainly if there is not."""
    n = len(sel)
    span = float(y[sel].max() - y[sel].min()) if n else 0.0
    rec = dict(n=n, span=span)
    if n < 6:
        # Leave-one-out on five texts trains on four.  A penalised fit on four
        # points in several hundred dimensions returns the training mean plus
        # noise; reporting its correlation would be reporting the noise.
        rec["status"] = "too small to fit"
        print(f"  {label:<28}{n:>4}{span:>7.0f}   not fittable "
              f"(leave-one-out trains on {max(n-1,0)})")
    else:
        pred = loo(M[sel], y[sel])
        corr = float(np.corrcoef(pred, y[sel])[0, 1])
        pv, n95 = permutation_p(M[sel], y[sel], corr, reps=perms)
        rec.update(status="fitted",
                   mae=float(np.abs(pred - y[sel]).mean()),
                   baseline=float(np.abs(y[sel] - y[sel].mean()).mean()),
                   corr=corr, perm_p=pv, null_p95=n95,
                   rho=spearman(pred, y[sel]),
                   slope=float(np.polyfit(y[sel], pred, 1)[0]))
        print(f"  {label:<28}{n:>4}{span:>7.0f}{rec['mae']:>7.0f}"
              f"{rec['baseline']:>7.0f}{corr:>+8.3f}{rec['slope']:>+7.2f}"
              f"{pv:>8.3f}{n95:>+9.3f}")
    p, nmin = hebrew_power_at(max(n, 1))
    rec["power_at_n"] = p
    rec["extrapolated"] = n < nmin
    out[label] = rec
    return rec


def corpus(genres):
    """Load and standardize over exactly the books being compared.

    This matters more than it looks.  Standardization is fitted on whatever is
    loaded, so loading all 25 books and then filtering to prophecy is a
    different preprocessing from loading prophecy alone, and gives a different
    correlation for the identical subset.  The prophecy analysis below is run
    on a prophecy-only load so that its bottom row reproduces the published
    §4.1 figure exactly and the tiers can be read against it.
    """
    d = HD.load_hebrew(genres=genres, extra_units=())
    M, _ = DATA.text_means(d)
    y = np.asarray(d["prior_mu"], float)
    names = [str(t) for t in d["texts"]]
    return d, M, y, names, np.asarray(d["prior_sd"], float)


if __name__ == "__main__":
    d, M, y, names, sig = corpus(("prophecy",))
    names = np.array(names)
    have = np.array([n in TIER for n in names])
    missing = [n for n in names if n not in TIER]
    if missing:
        print(f"  NOT TIERED (excluded): {', '.join(missing)}\n")
    tier = np.array([TIER.get(n, ("?", ""))[0] for n in names])

    print("anchor tiers, all 25 books")
    for t in ("1a", "1b", "2", "3"):
        bks = sorted(k for k in TIER if TIER[k][0] == t)
        print(f"  {t:<3}{len(bks):>2} books   {', '.join(bks)}")
    print()

    out = {"tiers": {n: TIER[n][0] for n in TIER},
           "rationale": {n: TIER[n][1] for n in TIER}}

    ok = ~np.isnan(y) & have
    hdr = (f"  {'anchor set':<28}{'n':>4}{'span':>7}{'MAE':>7}"
           f"{'base':>7}{'corr':>8}{'slope':>7}{'perm p':>8}{'null p95':>9}")

    print("WITHIN PROPHECY  (the non-circular test of §4.1)")
    print(hdr)
    res_p = {}
    for keep, label in TIER_SETS:
        sel = np.where(ok & np.isin(tier, list(keep)))[0]
        run(label, sel, M, y, res_p)
    out["prophecy_semantic"] = res_p

    print("\n  mechanical check, by the manifest's own sigma")
    print(hdr)
    res_s = {}
    for c in SIGMA_CUTS:
        sel = np.where(ok & (sig <= c))[0]
        lab = f"sigma <= {c} yr" if c < 1000 else "all sigmas"
        run(lab, sel, M, y, res_s)
    out["prophecy_sigma"] = res_s

    print("\nALL GENRES  (circular by construction; reported for completeness)")
    print(hdr)
    d2, M2, y2, names2, _ = corpus(("prophecy", "narrative", "poetry",
                                    "wisdom", "apocalyptic"))
    tier2 = np.array([TIER.get(n, ("?", ""))[0] for n in names2])
    ok2 = ~np.isnan(y2) & np.array([n in TIER for n in names2])
    res_a = {}
    for keep, label in TIER_SETS:
        sel = np.where(ok2 & np.isin(tier2, list(keep)))[0]
        run(label, sel, M2, y2, res_a)
    out["all_genres_semantic"] = res_a

    # -----------------------------------------------------------------
    # Where a restricted tier does correlate, is it ordering texts in time
    # or sorting them into two eras?
    #
    # This is the same question criterion 1 asks of the whole corpus, asked
    # again of the subset that looked most promising.  A pooled correlation
    # that disappears, or reverses, inside each era is a two-cluster contrast
    # wearing a correlation's clothes.  586 BCE is used as the split because
    # it is the one date in the corpus nobody disputes.
    # -----------------------------------------------------------------
    print("\nIS THE RESTRICTED-TIER CORRELATION CHRONOLOGICAL?")
    print("  the best-dated set, split at 586 BCE")
    print(f"  {'subset':<26}{'n':>4}{'span':>7}{'MAE':>7}{'base':>7}"
          f"{'corr':>8}{'perm p':>8}")
    res_e = {}
    s30 = np.where(ok & (sig <= 30))[0]
    for lab, sel in (("pre-exilic (before 586)", s30[y[s30] < -586]),
                     ("exilic and later", s30[y[s30] >= -586]),
                     ("both eras pooled", s30)):
        if len(sel) < 4:
            print(f"  {lab:<26}{len(sel):>4}   too few to fit")
            continue
        pred = loo(M[sel], y[sel])
        c = float(np.corrcoef(pred, y[sel])[0, 1])
        pv, _ = permutation_p(M[sel], y[sel], c, reps=400)
        rec = dict(n=int(len(sel)),
                   span=float(y[sel].max() - y[sel].min()),
                   mae=float(np.abs(pred - y[sel]).mean()),
                   baseline=float(np.abs(y[sel] - y[sel].mean()).mean()),
                   corr=c, perm_p=pv,
                   books=sorted(str(names[i]) for i in sel))
        res_e[lab] = rec
        print(f"  {lab:<26}{rec['n']:>4}{rec['span']:>7.0f}{rec['mae']:>7.0f}"
              f"{rec['baseline']:>7.0f}{c:>+8.3f}{pv:>8.3f}")
    out["era_split"] = res_e

    print("\npower available at each anchor set, for a Greek-sized effect")
    print(f"  {'anchor set':<28}{'n':>4}{'detection':>11}")
    for lab, r in res_p.items():
        mark = "  (extrapolated below the measured range)" if r["extrapolated"] else ""
        print(f"  {lab:<28}{r['n']:>4}{r['power_at_n']:>10.1%}{mark}")

    json.dump(out, open(os.path.join(RES, "anchor_tiers.json"), "w"), indent=1)
    print("\n  wrote results/anchor_tiers.json")
