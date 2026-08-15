"""
Why discrimination succeeds where dating fails: the two effects are not the
same size, and they can be put on one axis.

The paper reports that the same features separate sources at 0.87 to 0.94 and
cannot order books in time at all.  That looks paradoxical only until both are
measured as what they are: distances between group centroids in one standardized
feature space.  This script measures every contrast the same way, so the numbers
can sit in a single column.

The measurement needs one correction to be meaningful.  In a 582-dimensional
space, two centroids estimated from n1 and n2 chunks are separated by
sqrt(p(1/n1 + 1/n2)) purely from sampling noise, which with p = 582 and n around
30 is about six units -- larger than some of the real effects.  Raw centroid
distance would therefore rank contrasts mostly by how few chunks they have.  So
each contrast is compared against its own permutation null: the labels are
shuffled within the pair, the centroid distance recomputed, and what is reported
is the observed distance, the null median, and the excess over it.  The excess is
the part that is not an artifact of dimension and sample size.

The chronological contrast is measured identically.  Splitting the prophetic
books at 586 BCE gives two groups of books, and the distance between their
centroids is the same quantity as the distance between P and JE.  That is the
comparison the paper needs, and it is the one that answers the question directly:
a source difference and two centuries of elapsed time, on the same ruler.

The injection floor is carried alongside for scale.  A per-century amplitude A
sustained over the corpus's 410-year span is a total profile shift of 4.1A, in
these same standardized units, so the detectability floor and the observed
separations are directly comparable.
"""
import os
import json
import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(H, "results")

META = {"chunk_id", "unit", "date_bce", "genre", "register", "n_words",
        "sigma", "book", "n_clauses", "date_ce"}

SPAN_CENTURIES = 4.10        # 760 to 350 BCE, the prophetic corpus
A_FLOOR = 1.75               # detectability floor, fine grid, corrected features
A_REAL_HEB = 0.59            # amplitude equivalent of the observed Hebrew signal
A_REAL_GRK = 0.70            # the measured Greek effect

# Contrasts, each a pair of unit labels.  Sources first, then the chronological
# ones, then a same-era control that ought to be large if the features track
# book identity rather than date.
PAIRS = [
    # the three documentary sources, all pairs, so no one comparison is
    # doing the work
    ("P_source", "JE_source", "P vs JE", "torah"),
    ("D_source", "P_source", "D vs P", "torah"),
    ("D_source", "JE_source", "D vs JE", "torah"),
    # divisions inside a single book, where subject and vocabulary are shared
    ("Lev_Holiness", "Lev_Priestly", "H vs P (Leviticus)", "within"),
    ("D_Code", "D_Frame", "D code vs D frame", "within"),
    ("Jer_DTR", "Jer_oracle", "Jer prose vs oracles", "within"),
    ("Isaiah_1", "Isaiah_2", "Isaiah 1-39 vs 40-55", "within"),
    ("Isaiah_2", "Isaiah_3", "Isaiah 40-55 vs 56-66", "within"),
    ("Isaiah_1", "Isaiah_3", "Isaiah 1-39 vs 56-66", "within"),
    # the school claim that does not come out
    ("DtrH", "JE_source", "DtrH vs JE", "source"),
]


def load():
    dtr = pd.read_csv("/home/claude/dtr_big_500.csv")
    tgt = pd.read_csv("/home/claude/target_chunks_500.csv")
    big = pd.read_csv("/home/claude/big_features_500_v2.csv")
    keep = sorted(set(dtr.columns) & set(tgt.columns) & set(big.columns))
    if len(keep) < 100:
        raise SystemExit(f"only {len(keep)} shared columns")
    D = pd.concat([f[keep] for f in (dtr, tgt, big)], ignore_index=True)
    feats = sorted(set(D.columns) - META)
    X = D[feats].astype(float)
    good = (X.std() > 0) & (X.isna().mean() < 0.2)
    X = X.loc[:, good.values]
    X = ((X - X.mean()) / X.std()).fillna(0.0)
    return D, X.values


def loo_accuracy(Z, mask_a, mask_b):
    """Leave-one-chunk-out nearest centroid, reported alongside the distance.

    Accuracy and separation answer different questions.  Accuracy says whether
    a passage can be assigned; separation says how far apart the groups are.
    Two well-separated groups of very unequal size can give a high accuracy
    that is mostly the majority class, so both are printed.
    """
    idx = np.where(mask_a | mask_b)[0]
    y = np.where(mask_a[idx], 0, 1)
    W = Z[idx]
    hit = 0
    for i in range(len(W)):
        tr = np.arange(len(W)) != i
        d = [np.linalg.norm(W[i] - W[tr & (y == c)].mean(0)) for c in (0, 1)]
        hit += int(np.argmin(d)) == y[i]
    return hit / len(W), float(max((y == 0).mean(), (y == 1).mean()))


def separation(Z, mask_a, mask_b, reps=400, seed=0):
    """Centroid distance, with the sampling floor measured rather than assumed."""
    obs = float(np.linalg.norm(Z[mask_a].mean(0) - Z[mask_b].mean(0)))
    idx = np.where(mask_a | mask_b)[0]
    na = int(mask_a.sum())
    rng = np.random.default_rng(seed)
    null = np.empty(reps)
    for i in range(reps):
        p = rng.permutation(idx)
        null[i] = np.linalg.norm(Z[p[:na]].mean(0) - Z[p[na:]].mean(0))
    med = float(np.median(null))
    return dict(observed=obs, null_median=med, excess=obs - med,
                ratio=obs / med, n_a=na, n_b=int(mask_b.sum()),
                p=float((null >= obs).mean()))


if __name__ == "__main__":
    D, Z = load()
    unit = D.unit.values
    print(f"{Z.shape[1]} features, {len(D)} chunks\n")
    print(f"  {'contrast':<34}{'n':>9}{'dist':>8}{'null':>8}"
          f"{'excess':>9}{'acc':>7}{'base':>7}{'p':>7}")
    out = {}

    for a, b, label, kind in PAIRS:
        ma, mb = unit == a, unit == b
        if not ma.sum() or not mb.sum():
            print(f"  {label:<34}  missing")
            continue
        r = separation(Z, ma, mb)
        r["accuracy"], r["baseline"] = loo_accuracy(Z, ma, mb)
        r["kind"] = kind
        out[label] = r
        print(f"  {label:<34}{r['n_a']:>4}/{r['n_b']:<4}{r['observed']:>8.1f}"
              f"{r['null_median']:>8.1f}{r['excess']:>9.1f}"
              f"{r['accuracy']:>7.2f}{r['baseline']:>7.2f}{r['p']:>7.3f}")

    # ---- the chronological contrast, measured the same way ---------------
    # Prophetic books only, so this is the non-circular comparison, and split
    # at 586 because that is the one date nobody disputes.
    proph = D.genre.values == "prophecy"
    dates = pd.to_numeric(D.date_bce, errors="coerce").values
    early = proph & (dates > 586)
    late = proph & (dates <= 586) & ~np.isnan(dates)
    r = separation(Z, early, late)
    r["accuracy"], r["baseline"] = loo_accuracy(Z, early, late)
    r["kind"] = "time"
    out["pre-exilic vs exilic prophecy"] = r
    print(f"  {'pre-exilic vs exilic prophecy':<34}{r['n_a']:>4}/{r['n_b']:<4}"
          f"{r['observed']:>8.1f}{r['null_median']:>8.1f}{r['excess']:>9.1f}"
          f"{r['accuracy']:>7.2f}{r['baseline']:>7.2f}{r['p']:>7.3f}")

    # a same-era, different-book control: if book identity dominates date, this
    # should behave like a source contrast and not like the chronological one
    for a, b, label in (("Isaiah_2", "Ezekiel", "Isaiah 40-55 vs Ezekiel (35 yr apart)"),):
        ma, mb = unit == a, unit == b
        if ma.sum() and mb.sum():
            r = separation(Z, ma, mb)
            r["accuracy"], r["baseline"] = loo_accuracy(Z, ma, mb)
            r["kind"] = "control"
            out[label] = r
            print(f"  {label:<34}{r['n_a']:>4}/{r['n_b']:<4}{r['observed']:>8.1f}"
                  f"{r['null_median']:>8.1f}{r['excess']:>9.1f}"
                  f"{r['accuracy']:>7.2f}{r['baseline']:>7.2f}{r['p']:>7.3f}")

    # ---- the injection scale --------------------------------------------
    print(f"\n  for scale, a sustained per-century shift over the "
          f"{SPAN_CENTURIES:.2f}-century prophetic span:")
    for name, A in (("observed Hebrew signal", A_REAL_HEB),
                    ("the Greek effect, if Hebrew had it", A_REAL_GRK),
                    ("Hebrew detectability floor", A_FLOOR)):
        print(f"    {name:<38}A = {A:.2f}  ->  total shift "
              f"{A * SPAN_CENTURIES:>5.1f}")
    out["_scale"] = dict(span_centuries=SPAN_CENTURIES,
                         A_real_hebrew=A_REAL_HEB, A_real_greek=A_REAL_GRK,
                         A_floor=A_FLOOR,
                         shift_real=A_REAL_HEB * SPAN_CENTURIES,
                         shift_greek=A_REAL_GRK * SPAN_CENTURIES,
                         shift_floor=A_FLOOR * SPAN_CENTURIES)
    json.dump(out, open(os.path.join(RES, "effect_sizes.json"), "w"), indent=1)
    print("\n  wrote results/effect_sizes.json")
