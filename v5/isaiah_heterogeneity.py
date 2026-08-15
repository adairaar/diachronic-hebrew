"""
Is Isaiah 1-39 internally heterogeneous, and where?

This is the one Hebrew question the corpus can actually support, and it is worth
being clear about why.  Dating fails here: within the prophecy genre the
estimator recovers chronology at rho -0.19, and pre-exilic versus exilic
classification runs at AUC 0.514.  Discrimination succeeds: books separate from
one another at 0.87 to 1.00, including books thirty-five years apart in the same
genre.  Interpolation detection needs only the second capability.  It does not
ask when a passage was written, only whether it patterns with the rest of its
book, and that is a question about textual homogeneity rather than chronology.

Three measurements, and a control that decides whether any of them mean
anything.

  dispersion   how far each chunk sits from its own book's centre, with the
               chunk excluded from that centre.  Compared across books, so
               Isaiah 1-39 has something to be unusual against.
  affinity     for each chunk, which book's centroid is nearest, again with the
               chunk held out of its own book's centroid.  A chunk of Isaiah
               1-39 that sits closer to Isaiah 40-55 or to Ezekiel than to the
               rest of Isaiah 1-39 is a candidate.
  position     chunks are sequential, so a chunk index maps onto a chapter
               range.  The mapping is linear and therefore approximate -- 26
               chunks over 39 chapters, about 1.5 chapters each -- so it locates
               a region, not a verse.

The control matters more than the measurements.  Any book will have a most
distant chunk; the question is whether Isaiah 1-39 has more, or more extreme,
than books of comparable size that are not suspected of composite origin.
Jeremiah's oracles (28 chunks) and Ezekiel (51) are the natural comparanda: same
genre, same corpus, similar or larger size.  Both are themselves redactionally
complex, which makes the comparison conservative rather than clean -- if Isaiah
1-39 stands out against THOSE, the effect is not subtle.

What this cannot do: say that an outlying chunk is LATE.  It says the chunk does
not pattern with its neighbours.  Difference of author, of source, of genre
within the book, or of subject matter would all produce the same signature, and
nothing here distinguishes them.  The value is in whether the flagged regions
coincide with those independently identified on literary grounds, and that
comparison is left to the reader rather than scored here, because scoring it
against a list we chose after seeing the output would be the same circularity
this project exists to avoid.
"""
import os
import json
import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(H)
RES = os.path.join(H, "results")

META = {"chunk_id", "unit", "date_bce", "genre", "register", "n_words",
        "sigma", "book"}
# unit -> (first chapter, last chapter), from the extractor's own definitions
RANGES = {"Isaiah_1": (1, 39), "Isaiah_2": (40, 55), "Isaiah_3": (56, 66),
          "Zechariah_1": (1, 8), "Zechariah_2": (9, 14)}


def load():
    B = pd.read_csv(os.path.join(REPO, "big_features_500.csv"))
    B["book"] = B.unit.str.replace(r"_c\d+$", "", regex=True)
    B["seq"] = B.chunk_id.str.extract(r"_c(\d+)$").astype(int)
    feats = [c for c in B.columns if c not in META and c != "seq"]
    X = B[feats].astype(float)
    good = (X.std() > 0) & (X.isna().mean() < 0.2)
    X = X.loc[:, good.values]
    X = ((X - X.mean()) / X.std()).fillna(0.0)
    return B, X.values


def centroids_excluding(X, books, i):
    """Centroid of every book, with chunk i removed from its own book."""
    out = {}
    for b in np.unique(books):
        m = (books == b)
        if books[i] == b:
            m = m & (np.arange(len(books)) != i)
        if m.sum():
            out[b] = X[m].mean(0)
    return out


def chapter_span(book, seq, n_chunks):
    if book not in RANGES:
        return ""
    lo, hi = RANGES[book]
    a = lo + (hi - lo + 1) * seq / n_chunks
    b = lo + (hi - lo + 1) * (seq + 1) / n_chunks
    return f"ch {a:.0f}-{b:.0f}"


if __name__ == "__main__":
    B, X = load()
    books = B.book.values
    keep = [b for b in np.unique(books) if (books == b).sum() >= 8]
    print(f"books with at least 8 chunks: {', '.join(keep)}\n")

    # ---- 1. dispersion, per book -------------------------------------
    print("internal dispersion: distance of each chunk from its own book's")
    print("centre, that chunk excluded.  Scaled by the median across all books")
    print("so the numbers are comparable.\n")
    # A one-chunk book has no centroid once its only chunk is removed, so its
    # distance is undefined rather than zero.  Nahum and Obadiah are in that
    # position; they are excluded rather than silently scored.
    d_own = np.full(len(X), np.nan)
    for i in range(len(X)):
        c = centroids_excluding(X, books, i)
        if books[i] in c:
            d_own[i] = np.linalg.norm(X[i] - c[books[i]])
    scale = np.nanmedian(d_own)
    print(f"  {'book':<16}{'n':>4}{'median':>9}{'90th pct':>10}{'max':>8}")
    stats = {}
    for b in keep:
        v = d_own[books == b] / scale
        stats[b] = dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)),
                        mx=float(v.max()), n=int((books == b).sum()))
        print(f"  {b:<16}{stats[b]['n']:>4}{stats[b]['median']:>9.2f}"
              f"{stats[b]['p90']:>10.2f}{stats[b]['mx']:>8.2f}")

    # ---- 2. affinity, for the prophetic comparanda --------------------
    print("\nchunks whose nearest book centroid is NOT their own")
    print(f"  {'chunk':<18}{'position':<12}{'nearest book':<16}"
          f"{'d(own)':>8}{'d(near)':>9}")
    rows = []
    for b in ("Isaiah_1", "Jer_oracle", "Ezekiel"):
        idx = np.where(books == b)[0]
        n_ch = len(idx)
        flagged = 0
        for i in idx:
            c = centroids_excluding(X, books, i)
            names = list(c)
            names = [k for k in names if c[k] is not None]
            dist = np.array([np.linalg.norm(X[i] - c[k]) for k in names])
            near = names[int(np.argmin(dist))]
            if near != b:
                flagged += 1
                pos = chapter_span(b, int(B.seq.values[i]), n_ch)
                rows.append(dict(book=b, chunk=B.chunk_id.values[i], pos=pos,
                                 nearest=near,
                                 d_own=float(dist[names.index(b)]),
                                 d_near=float(dist.min())))
                print(f"  {B.chunk_id.values[i]:<18}{pos:<12}{near:<16}"
                      f"{dist[names.index(b)]:>8.1f}{dist.min():>9.1f}")
        print(f"  -- {b}: {flagged} of {n_ch} chunks "
              f"({100*flagged/n_ch:.0f}%)\n")
        stats.setdefault(b, {})["flagged_frac"] = flagged / n_ch

    # ---- 3. the most distant chunks of Isaiah 1-39 --------------------
    idx = np.where(books == "Isaiah_1")[0]
    v = d_own[idx] / scale
    o = np.argsort(-v)
    print("Isaiah 1-39, chunks ranked by distance from the rest of the book")
    print(f"  {'chunk':<18}{'position':<12}{'distance':>10}")
    for k in o:
        print(f"  {B.chunk_id.values[idx[k]]:<18}"
              f"{chapter_span('Isaiah_1', int(B.seq.values[idx[k]]), len(idx)):<12}"
              f"{v[k]:>10.2f}")

    json.dump(dict(stats=stats, flagged=rows),
              open(os.path.join(RES, "isaiah_heterogeneity.json"), "w"),
              indent=1)
