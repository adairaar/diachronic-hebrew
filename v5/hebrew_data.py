"""
Load the Hebrew corpus, grouped by GENRE and never by register.

That choice is forced by tonight's Greek result and it is the single most
important decision in the Hebrew half of this work.

On Greek, placing every text at its register's central date -- using no language
at all -- gave MAE 77 years and correlation 0.89, better than any model we
fitted.  Register there is only partly a chronological judgment: the Atticizers
are late texts imitating an early register, so the label is not simply a date in
disguise.  In Hebrew it is.  SBH, Transitional and LBH ARE a periodisation;
"Standard Biblical Hebrew" means "the Hebrew of the monarchic period" by
definition.  Feeding that label to a dating model and reporting the group's
centre would not be a weak result, it would be a restatement of the input with
a standard deviation attached -- exactly the failure mode of v2.

Genre is different.  Prophecy, narrative, poetry and wisdom are literary-form
classifications that do not encode a date, and the corpus supports one of them
properly:

    prophecy    17 books, 160 chunks, 760 -> 350 BCE     a 410-year span
    narrative    5 books,  102 chunks, 400 -> 300 BCE    a 100-year span
    poetry       1 book  (Lamentations, 570)
    wisdom       1 book  (Ecclesiastes, 250)
    apocalyptic  1 book  (Daniel, 167)

Two things follow immediately.

Prophecy is the only group that can support within-group dating, and it spans
all three registers, so a slope fitted inside it is not a register contrast.

Narrative cannot be dated at all: its five anchors occupy a hundred post-exilic
years.  Under the Greek finding, any narrative target is placed near that
group's centre of about 350 BCE regardless of its language.  v4 reported JE at
418, D at 372 and P at 340.  Those are not dates; they are the narrative
register's centre of mass, which is why 97% of date-scrambled corpora
reproduced them.

Dates are stored CE-negative, matching the Greek loader, so a single sign
convention holds across both corpora.
"""
import json
import os
import re
import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(H)
META = {"chunk_id", "unit", "date_bce", "genre", "register", "n_words",
        "sigma", "date_ce"}


def _manifest():
    p = os.path.join(REPO, "gt", "hebrew", "corpus_manifest_v2.json")
    m = json.load(open(p))
    out = {}
    for sec in ("training", "holdouts"):
        for t in m.get(sec, []):
            if isinstance(t, dict) and "id" in t:
                out[t["id"]] = t
    return out


def load_hebrew(train_csv=None, poem_csv=None, genres=("prophecy",),
                extra_units=(), target_genre="poetry"):
    """Return the arrays HBayes needs, grouped by genre.

    genres      which literary forms to include as the modelling group
    extra_units unit names from the poem file to carry along as targets
    """
    # HEB_FEATURES lets the corrected extraction be swapped in without editing
    # any caller, so the two versions run through identical code.
    train_csv = train_csv or os.environ.get("HEB_FEATURES") or os.path.join(
        REPO, "big_features_500.csv")
    poem_csv = poem_csv or os.path.join(REPO, "poem_chunks.csv")
    man = _manifest()

    B = pd.read_csv(train_csv)
    B["book"] = B.unit.str.replace(r"_c\d+$", "", regex=True)
    B = B[B.genre.isin(genres)].copy()

    P = pd.read_csv(poem_csv)
    P = P[P.unit.isin(extra_units)].copy()
    P["book"] = P.unit
    # The archaic poems carry no genre in the extraction, and assigning one is
    # not bookkeeping -- it is the load-bearing assumption of the whole design.
    # On Greek, group membership alone accounted for essentially all of the
    # apparent dating accuracy, so whatever group these poems are placed in
    # supplies most of the answer before a single feature is read.  It is set
    # here, by hand, so that it is visible and arguable rather than implicit.
    P["genre"] = target_genre

    # Intersecting with the poem file is only meaningful when poems are
    # actually being carried.  With extra_units empty, P has no rows, and
    # intersecting anyway lets a file that contributes nothing silently delete
    # columns from the training matrix -- which is how the restored clause
    # features went missing on their first pass through here.
    cols = set(B.columns)
    if len(P):
        cols &= set(P.columns)
    feats = sorted(cols - META - {"book"})
    parts = [B[["book", "genre"] + feats]]
    if len(P):
        parts.append(P[["book", "genre"] + feats])
    D = pd.concat(parts, ignore_index=True)

    X = D[feats].astype(float)
    good = (X.std() > 0) & (X.isna().mean() < 0.2)
    feats = list(np.array(feats)[good.values])
    X = X[feats].fillna(X[feats].median())
    X = (X - X.mean()) / X.std()

    books = list(pd.unique(D.book))
    bindex = {b: i for i, b in enumerate(books)}
    prior_mu, prior_sd = [], []
    for b in books:
        t = man.get(b)
        if t is None:                       # a target: no informative prior
            prior_mu.append(np.nan)
            prior_sd.append(np.nan)
        else:
            prior_mu.append(-float(t["date_bce"]))     # CE-negative
            prior_sd.append(float(t.get("date_sigma", 60)))

    gen = sorted(pd.unique(D.genre))
    gindex = {g: i for i, g in enumerate(gen)}
    genre_of_book = np.array([D[D.book == b].genre.iloc[0] for b in books])

    return dict(
        feat=X.values.astype("float32"),
        text_idx=np.array([bindex[b] for b in D.book]),
        genre_idx=np.array([gindex[g] for g in D.genre]),
        reg_idx=np.zeros(len(D), int),
        reg_of_text=np.zeros(len(books), int),
        n_reg=1,
        texts=books, genres=gen, registers=["all"],
        prior_mu=np.array(prior_mu), prior_sd=np.array(prior_sd),
        genre_of_text=genre_of_book,
        register=np.array(["all"] * len(books)),
        atticizing=np.zeros(len(books), bool),
        n_pass=len(D), n_text=len(books), n_genre=len(gen), n_feat=len(feats),
        feature_names=feats)


if __name__ == "__main__":
    for gs in (("prophecy",), ("prophecy", "poetry"),
               ("prophecy", "poetry", "narrative", "wisdom", "apocalyptic")):
        d = load_hebrew(genres=gs, extra_units=("SongSea_poem",))
        anc = ~np.isnan(d["prior_mu"])
        print(f"{'+'.join(gs)[:44]:<46}{d['n_text']:>3} texts "
              f"{d['n_pass']:>4} chunks {d['n_feat']:>4} feats  "
              f"anchored {int(anc.sum())}  "
              f"{d['prior_mu'][anc].min():.0f} to {d['prior_mu'][anc].max():.0f}")
