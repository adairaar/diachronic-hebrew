"""
Load a corpus into the arrays HBayes needs.

Greek comes first deliberately.  It is the larger corpus, its dates rest on
biography and historical record rather than on literary judgment, and it
contains a group of texts -- the Second Sophistic Atticizers -- who are known to
have archaized deliberately.  That last group is a positive control: their true
dates are secure, so a model that fails to date them early has failed a test
whose answer is known in advance.  Only after the method has been validated
there does it get applied to the Hebrew Bible, where the dates are what is in
question.

Two conventions, fixed here so nothing downstream has to guess.

  Dates are CE throughout, negative for BCE.  Later is larger.  The Hebrew side
  of the old work used positive BCE numbers, which inverted the sign of every
  slope relative to Greek; that is not repeated.

  Every text carries its own date_sigma from the corpus manifest.  A text whose
  date is fixed by a securely dated event gets a small sigma, one placed by
  argument gets a large one, and the model is told the difference rather than
  being left to assume they are alike.
"""
import json
import numpy as np
import pandas as pd


META = {"chunk_id", "unit", "date_ce", "register", "genre", "author"}


def load_greek(chunk_csv, manifest_json, min_passages=2, exclude_quote_heavy=False):
    """Return everything the model needs, plus the bookkeeping to interpret it.

    Atticizing texts are marked but not dropped: which texts are treated as
    training and which as held-out targets is a decision for the caller, so that
    the same loader serves the validation run and the archaizing test.
    """
    man = {t["id"]: t for t in json.load(open(manifest_json))}
    D = pd.read_csv(chunk_csv)

    if exclude_quote_heavy:
        heavy = {k for k, v in man.items() if v.get("quote_heavy")}
        D = D[~D.unit.isin(heavy)]

    keep = D.groupby("unit").size()
    D = D[D.unit.isin(keep[keep >= min_passages].index)].reset_index(drop=True)

    feats = [c for c in D.columns if c not in META]
    X = D[feats].astype(float)
    # drop features that are constant or mostly missing before standardizing:
    # a constant column carries no information and a mostly-empty one carries
    # mostly imputation
    good = (X.std() > 0) & (X.isna().mean() < 0.2)
    feats = list(np.array(feats)[good.values])
    X = X[feats].fillna(X[feats].median())
    X = (X - X.mean()) / X.std()          # standardized, so priors are on one scale

    texts = list(pd.unique(D.unit))
    tindex = {t: i for i, t in enumerate(texts)}
    genres = sorted(pd.unique(D.genre))
    gindex = {g: i for i, g in enumerate(genres)}
    registers = sorted({man[t].get("register", "") for t in texts})
    rindex = {r: i for i, r in enumerate(registers)}

    prior_mu = np.array([float(man[t]["date_ce"]) for t in texts])
    prior_sd = np.array([float(man[t].get("date_sigma", 50)) for t in texts])
    register = np.array([man[t].get("register", "") for t in texts])
    genre_of_text = np.array([man[t]["genre"] for t in texts])

    return dict(
        feat=X.values.astype("float32"),
        text_idx=np.array([tindex[u] for u in D.unit]),
        genre_idx=np.array([gindex[g] for g in D.genre]),
        reg_idx=np.array([rindex[man[u].get("register", "")] for u in D.unit]),
        reg_of_text=np.array([rindex[man[t].get("register", "")] for t in texts]),
        texts=texts, genres=genres, registers=registers,
        n_reg=len(registers),
        prior_mu=prior_mu, prior_sd=prior_sd,
        register=register, genre_of_text=genre_of_text,
        atticizing=(register == "Atticizing"),
        n_pass=len(D), n_text=len(texts), n_genre=len(genres), n_feat=len(feats),
        feature_names=feats,
    )


def text_means(d):
    """Mean standardized profile per text, plus each text's passage count.

    Used by the closed-form date recovery in holdout2.py, which needs a text's
    average profile and how many passages it rests on.
    """
    M = np.zeros((d["n_text"], d["n_feat"]))
    cnt = np.zeros(d["n_text"])
    np.add.at(M, d["text_idx"], d["feat"])
    np.add.at(cnt, d["text_idx"], 1.0)
    return M / cnt[:, None], cnt


def mask_dates(d, hold):
    """Return (mu, sd) with the held-out texts' own priors removed.

    A held-out text is dated by the language alone: its informative prior is
    replaced by NaN, which the model reads as "use the flat range prior".  This
    is acceptance criterion (c).  Validating a text under its own scholarly
    prior measures the prior, which is what the v2 implementation did.
    """
    mu = d["prior_mu"].astype(float).copy()
    sd = d["prior_sd"].astype(float).copy()
    mu[hold] = np.nan
    sd[hold] = np.nan
    return mu, sd


if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = load_greek(os.path.join(here, "data", "greek_chunks_500.csv"),
                   os.path.join(here, "data", "greek_manifest.json"))
    print(f"{d['n_text']} texts, {d['n_pass']} passages, {d['n_feat']} features, "
          f"{d['n_genre']} genres")
    print(f"dates {d['prior_mu'].min():.0f} to {d['prior_mu'].max():.0f} CE")
    print(f"date_sigma: min {d['prior_sd'].min():.0f} median "
          f"{np.median(d['prior_sd']):.0f} max {d['prior_sd'].max():.0f}")
    print(f"Atticizing texts (the positive control): {d['atticizing'].sum()}")
    import collections
    print("passages per text: min %d median %d max %d" % (
        *(lambda c: (min(c), sorted(c)[len(c)//2], max(c)))(
            list(collections.Counter(d["text_idx"]).values())),))
