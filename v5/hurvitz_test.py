"""
Do the standard LBH criteria track date INSIDE a genre?

The criteria of Hurvitz, Polzin and their successors are the working apparatus
of Biblical Hebrew dating.  They were established by contrasting a set of books
agreed to be Late Biblical Hebrew -- Chronicles, Ezra, Nehemiah, Esther,
Daniel, Ecclesiastes -- against a set agreed to be Standard Biblical Hebrew, and
a feature qualifies as late by showing late distribution, having an SBH
alternative, and appearing in the post-biblical corpora.

That procedure guarantees the criteria separate SBH from LBH.  It is what they
were selected to do.  What it does not establish, and what does not appear to
have been tested, is whether they track date CONTINUOUSLY -- whether, among
texts of one literary genre, a book with more late features is actually later
than a book with fewer.  Every chronological use of the criteria assumes that,
and it is a separate claim from the one the selection procedure supports.

The Greek work says why the distinction matters.  There, group assignment
supplied essentially all of the apparent dating accuracy: placing each text at
its register's central date, using no language at all, beat every model we
fitted.  Criteria selected on a two-group contrast will reproduce that contrast
beautifully and may carry no within-group information whatever.

So two tests on the same feature set, with the same books:

  circular    can the criteria tell SBH from LBH?  They should; that is their
              definition, and a high number here is not evidence of anything.
  continuous  inside the prophecy genre -- 17 books, 760 to 350 BCE, spanning
              all three registers -- does a book's criteria score predict its
              date?

Reported per criterion as well as in aggregate, because a summary that hides
which individual features work would be the same mistake in miniature.  The
comparison set is the remaining hand-built features, which were not selected on
any chronological contrast: if the criteria carry chronology the ordinary
features lack, that difference should show.

The operationalisations are the v4 extraction's, not mine, and the criteria
list below is assembled from the standard descriptions.  Where a feature's
expected direction is unambiguous in the literature it is recorded, so that a
correlation with the WRONG sign counts against the criterion rather than for it.
"""
import os
import sys
import json
import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(H)
RES = os.path.join(H, "results")

# Classic criteria, with the direction the literature predicts for LATE Hebrew.
# +1 = the feature should INCREASE with lateness, -1 = decrease, 0 = cited as
# diagnostic without an agreed monotone direction.
CRITERIA = {
    "frac_ani":        (+1, "'ani displaces 'anokhi (Polzin's first criterion)"),
    "rate_ani":        (+1, "rate of 'ani"),
    "rate_anochi":     (-1, "'anokhi recedes"),
    "frac_she":        (+1, "relative she- for 'asher"),
    "rate_asher":      (-1, "'asher recedes"),
    "rate_wayyiqtol":  (-1, "waw-consecutive narrative recedes"),
    "frac_wqtl_wayq":  (+1, "weqatal displaces wayyiqtol"),
    "rate_inf_abs":    (-1, "infinitive absolute recedes"),
    "rate_ut_nouns":   (+1, "-ut abstract nouns increase"),
    "frac_baqash":     (+1, "biqqesh displaces sha'al"),
    "frac_qahal":      (+1, "qahal displaces 'edah"),
    "rate_const":      (-1, "construct chains recede"),
    "rate_prs":        (-1, "pronominal suffixes recede"),
    "frac_cpen":       (0,  "casus pendens (cited, direction disputed)"),
    "rate_cpen_1k":    (0,  "casus pendens per 1000 words"),
    "frac_nmcl":       (0,  "nominal clauses"),
    "frac_niphal":     (0,  "niphal for qal passive"),
    "frac_yld_nif":    (+1, "niphal of yld"),
    "frac_halak_piel": (+1, "piel of hlk"),
    "frac_ysf_qal":    (0,  "qal of ysf"),
    "frac_zaqaq":      (+1, "zqq"),
    "rate_terem":      (0,  "terem"),
    "frac_anachnu":    (+1, "'anachnu"),
}
META = {"chunk_id", "unit", "date_bce", "sigma", "genre", "register",
        "n_words"}


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def book_table(path):
    D = pd.read_csv(path)
    D["book"] = D.unit.str.replace(r"_c\d+$", "", regex=True)
    feats = [c for c in D.columns if c not in META and c != "book"]
    g = D.groupby("book")
    M = g[feats].mean()
    info = g[["date_bce", "genre", "register"]].first()
    return M, info, feats


if __name__ == "__main__":
    # optional path argument so the corrected extraction can be run against the
    # same code as the original, rather than compared across two scripts
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        REPO, "chunk_features_500.csv")
    print(f"features: {src}\n")
    M, info, feats = book_table(src)
    date = -info.date_bce.values.astype(float)          # CE-negative
    genre = info.genre.values
    reg = info.register.values
    crit = [f for f in feats if f in CRITERIA]
    other = [f for f in feats if f not in CRITERIA]
    print(f"{len(M)} books, {len(feats)} hand-built features: "
          f"{len(crit)} classic criteria, {len(other)} others\n")

    # ---- the circular test --------------------------------------------
    known = np.isin(reg, ["SBH", "LBH"])
    lab = (reg[known] == "LBH").astype(float)
    Xc = M[crit].values[known]
    Xc = (Xc - Xc.mean(0)) / (Xc.std(0) + 1e-9)
    hit = 0
    for i in range(len(Xc)):
        tr = np.setdiff1d(np.arange(len(Xc)), [i])
        c0 = Xc[tr][lab[tr] == 0].mean(0)
        c1 = Xc[tr][lab[tr] == 1].mean(0)
        hit += (np.linalg.norm(Xc[i] - c1) < np.linalg.norm(Xc[i] - c0)) == (lab[i] == 1)
    print(f"circular test  SBH vs LBH from the criteria alone: "
          f"{hit/len(Xc):.2f} accuracy on {len(Xc)} books "
          f"(baseline {max(lab.mean(), 1-lab.mean()):.2f})")
    print("  this is what the criteria were selected to do; it is not evidence")

    # ---- the continuous test ------------------------------------------
    ph = genre == "prophecy"
    print(f"\ncontinuous test  inside prophecy: {int(ph.sum())} books, "
          f"{date[ph].min():.0f} to {date[ph].max():.0f}, registers "
          f"{sorted(set(reg[ph]))}")

    rows = []
    for f in crit:
        want, note = CRITERIA[f]
        r_in = spearman(M[f].values[ph], date[ph])
        r_all = spearman(M[f].values, date)
        rows.append((f, want, r_all, r_in, note))
    rows.sort(key=lambda r: -abs(r[3]))
    print(f"\n  {'criterion':<18}{'dir':>4}{'rho all':>9}{'rho in genre':>14}"
          f"  {'agrees?':<9}{'note'}")
    for f, want, r_all, r_in, note in rows:
        ok = "" if want == 0 else ("yes" if np.sign(r_in) == want else "NO")
        print(f"  {f:<18}{('+' if want>0 else '-' if want<0 else '?'):>4}"
              f"{r_all:>9.2f}{r_in:>14.2f}  {ok:<9}{note[:38]}")

    # ---- which criteria carry any data at all -------------------------
    #
    # A criterion that is zero in every passage still contributes a rho, and
    # that rho is noise dressed as evidence.  Reporting the comparison over all
    # 23 therefore understates the criteria by padding them with columns that
    # could not have worked, and overstates them if the empty ones happen to
    # correlate.  Both figures are printed: the honest headline is the one over
    # the criteria that carry data.
    P = pd.read_csv(src)
    n_pass = len(P)
    nz = {f: int((P[f].astype(float).fillna(0) != 0).sum())
          for f in crit if f in P.columns}
    empty = sorted(f for f in nz if nz[f] == 0)
    rare = sorted((f for f in nz if 0 < nz[f] <= 30), key=lambda f: nz[f])
    usable = [f for f in crit if nz.get(f, 0) > 30]
    print(f"\ncoverage across {n_pass} passages")
    print(f"  zero in every passage: {len(empty)}  {', '.join(empty)}")
    print(f"  non-zero in 30 or fewer: {len(rare)}  "
          + ", ".join(f"{f} ({nz[f]})" for f in rare))
    print(f"  carrying usable data: {len(usable)} of {len(crit)}")

    rc_all = np.array([abs(r[3]) for r in rows])
    rc = np.array([abs(r[3]) for r in rows if r[0] in usable])
    ro = np.array([abs(spearman(M[f].values[ph], date[ph])) for f in other])
    print(f"\n  mean |rho| within prophecy")
    print(f"    all {len(rc_all)} criteria      {rc_all.mean():.3f}")
    print(f"    the {len(rc)} usable criteria  {rc.mean():.3f}")
    print(f"    other hand-built features  {ro.mean():.3f}  ({len(ro)} features)")

    rng = np.random.default_rng(0)

    def perm_p(vals):
        pool = np.concatenate([vals, ro])
        null = np.array([rng.permutation(pool)[:len(vals)].mean()
                         for _ in range(20000)])
        return float((null >= vals.mean()).mean())

    p_all, p_use = perm_p(rc_all), perm_p(rc)
    print(f"  permutation p that criteria beat the rest: "
          f"{p_all:.4f} over all, {p_use:.4f} over the usable")

    signed = [r for r in rows if r[1] != 0]
    signed_use = [r for r in signed if r[0] in usable]
    agree = sum(np.sign(r[3]) == r[1] for r in signed)
    agree_use = sum(np.sign(r[3]) == r[1] for r in signed_use)
    print(f"\n  criteria with a predicted direction: {len(signed)} "
          f"({len(signed_use)} of them usable)")
    print(f"  correlating in the predicted direction within genre: "
          f"{agree} of {len(signed)} (chance {len(signed)/2:.1f}); "
          f"{agree_use} of {len(signed_use)} usable "
          f"(chance {len(signed_use)/2:.1f})")

    json.dump(dict(circular_acc=float(hit / len(Xc)),
                   n_passages=n_pass,
                   empty=empty, rare={f: nz[f] for f in rare},
                   usable=usable,
                   mean_rho_criteria_all=float(rc_all.mean()),
                   mean_rho_criteria_usable=float(rc.mean()),
                   mean_rho_other=float(ro.mean()),
                   perm_p_all=p_all, perm_p_usable=p_use,
                   agree=int(agree), n_signed=int(len(signed)),
                   agree_usable=int(agree_use),
                   n_signed_usable=int(len(signed_use)),
                   per_criterion={r[0]: dict(direction=r[1], rho_all=r[2],
                                             rho_in_genre=r[3])
                                  for r in rows}),
              open(os.path.join(RES, "hurvitz_test.json"), "w"), indent=1)
