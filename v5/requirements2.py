"""
How many anchored texts would it take?  Second attempt, after the first one
measured its own artifact.

The first augmentation built synthetic texts by resampling the chunks of a
randomly chosen real text.  With more synthetic texts than real ones, texts got
reused, and two synthetic texts drawn from the same source differ ONLY by the
injected signal -- same author, same subject, same vocabulary, displaced along
the injected direction in proportion to their assigned date gap.  That is a
matched-pair design.  It made the date direction trivially identifiable and
roughly doubled the apparent detection rate: 56% against a real 25% at ten
texts, 81% against 40% at fourteen.  The validation printed those side by side
and I read "same ballpark" instead of "twice".

This version never reuses a text.  A synthetic text is built in two pieces:

  book effect   drawn from the observed between-text variation.  The real
                text-mean deviations span at most n-1 dimensions, so new texts
                are sampled as random Gaussian combinations of that observed
                structure -- a new text, not a copy of an old one, with the same
                covariance as the real ones in the directions where the corpus
                actually shows variation.
  chunk noise   the mean of n_b bootstrap draws from the pooled within-text
                chunk residuals, with n_b drawn from the real distribution of
                chunk counts.  This piece is full rank, so synthetic texts are
                not confined to a low-dimensional subspace, and short texts are
                as noisy as short texts really are.

The known limitation, stated rather than discovered later: synthetic texts
cannot vary in directions where the real corpus shows no between-text variation,
because those directions are unobserved.  That makes them slightly more alike
than real texts would be, so the requirement computed here remains a floor.

Validation is the same as before and this time it has to pass: at sizes where
real subsampling is possible, the synthetic detection rate must match the real
one, not merely trend with it.  If it does not, this file is discarded too.
"""
import os
import sys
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


DATA = _load("data")
HD = _load("hebrew_data")
DET = _load("detectability")

A_GREEK = 0.70
REPS = 30


class Generator:
    """Draws never-before-seen texts with the corpus's own statistics."""

    def __init__(self, feat, text_idx, keep):
        M = np.zeros((keep.max() + 1, feat.shape[1]))
        cnt = np.zeros(keep.max() + 1)
        np.add.at(M, text_idx, feat)
        np.add.at(cnt, text_idx, 1.0)
        M = M / np.maximum(cnt, 1)[:, None]
        self.mu = M[keep].mean(0)
        B = M[keep] - self.mu
        # observed between-text structure, as a basis with its own scales
        U, S, Vt = np.linalg.svd(B, full_matrices=False)
        k = max(1, len(keep) - 1)
        self.V = Vt[:k]
        s = S[:k] / np.sqrt(len(keep))

        # pooled within-text chunk residuals: full rank, drives short-text noise
        self.R = feat - M[text_idx]
        self.R = self.R[np.isin(text_idx, keep)]
        self.counts = cnt[keep].astype(int)

        # Variance-components correction.  The observed text means already
        # contain chunk noise -- a 1-chunk book's mean IS one noisy chunk -- so
        # sampling a base from their spread AND adding fresh chunk noise counts
        # it twice.  The first version of this did exactly that and validated
        # 35 points PESSIMISTIC, the mirror image of the reuse bug.  Here the
        # expected noise contribution is subtracted from the between-text
        # variance before the base is drawn, so base + noise reproduces the
        # observed spread rather than exceeding it.
        within = float((self.R ** 2).sum(1).mean())
        noise_in_means = float(np.mean(within / np.maximum(self.counts, 1)))
        observed = float((B ** 2).sum(1).mean())
        frac = max(0.0, 1.0 - noise_in_means / max(observed, 1e-9))
        self.s = s * np.sqrt(frac)
        self.frac = frac

    def draw(self, n_text, rng):
        c = rng.normal(size=(n_text, len(self.s)))
        base = self.mu + (c * self.s) @ self.V
        out = np.empty_like(base)
        for i in range(n_text):
            nb = self.counts[rng.integers(len(self.counts))]
            idx = rng.integers(len(self.R), size=max(nb, 1))
            out[i] = base[i] + self.R[idx].mean(0)
        return out


def detection(gen, n_text, span, amp, rng, date_pool, reps=REPS):
    p = gen.mu.shape[0]
    dp = np.asarray(date_pool, float)
    dp = (dp - dp.min()) / max(dp.max() - dp.min(), 1e-9)

    def one(a):
        dts = rng.choice(dp, n_text, replace=True) * span - span / 2
        M = gen.draw(n_text, rng)
        b = rng.normal(size=p); b /= np.linalg.norm(b)
        return DET.loo_rho(M + a * np.outer(dts / 100.0, b), dts)

    thr = np.percentile([one(0.0) for _ in range(reps)], 95)
    return np.mean([one(amp) > thr for _ in range(reps)]), thr


def real_detection(M, y, idx, amp, rng, reps=REPS):
    nf = M.shape[1]
    nl = [DET.loo_rho(M[idx], rng.permutation(y[idx])) for _ in range(reps)]
    thr = np.percentile(nl, 95)
    hits = 0
    for _ in range(reps):
        ys = rng.permutation(y[idx])
        b = rng.normal(size=nf); b /= np.linalg.norm(b)
        hits += DET.loo_rho(M[idx] + amp * np.outer(ys / 100.0, b), ys) > thr
    return hits / reps


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "greek"
    rng = np.random.default_rng(0)

    if which == "greek":
        d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                            os.path.join(H, "data", "greek_manifest.json"))
        g = np.array([str(x) for x in d["genre_of_text"]])
        sel = np.where(g == "prose_history")[0]
        label = "Greek prose_history"
    else:
        d = HD.load_hebrew(genres=("prophecy",), extra_units=())
        sel = np.where(~np.isnan(d["prior_mu"]))[0]
        label = "Hebrew prophecy"

    M, _ = DATA.text_means(d)
    y = d["prior_mu"].astype(float)
    gen = Generator(d["feat"], d["text_idx"], sel)

    print(f"=== {label} ===")
    print("validation: synthetic vs real subsamples, same size and span\n")
    print(f"  {'n':>4}{'real':>10}{'synthetic':>12}{'gap':>8}")
    gaps = []
    for n in (10, 14, 17, min(24, len(sel))):
        if n > len(sel):
            continue
        rr, ss = [], []
        for _ in range(5):
            idx = rng.choice(sel, n, replace=False)
            sp = y[idx].max() - y[idx].min()
            rr.append(real_detection(M, y, idx, A_GREEK, rng, reps=15))
            s, _ = detection(gen, n, sp, A_GREEK, rng, y[idx], reps=15)
            ss.append(s)
        gaps.append(abs(np.mean(rr) - np.mean(ss)))
        print(f"  {n:>4}{np.mean(rr):>10.0%}{np.mean(ss):>12.0%}"
              f"{np.mean(ss)-np.mean(rr):>+8.0%}")
    print(f"\n  worst gap {max(gaps):.0%}  "
          f"{'-- usable' if max(gaps) <= 0.15 else '-- TOO LARGE, discard'}")

    if max(gaps) <= 0.15:
        span = float(y[sel].max() - y[sel].min())
        print(f"\nrequirement at the measured Greek effect A = {A_GREEK}, "
              f"span held at this corpus's own {span:.0f} years")
        print(f"  {'texts':>7}{'detection':>12}")
        grid = {}
        for n in (17, 24, 30, 40, 50, 60, 80, 100):
            det, _ = detection(gen, n, span, A_GREEK, rng, y[sel])
            grid[n] = float(det)
            print(f"  {n:>7}{det:>12.0%}")
        need = next((n for n, v in grid.items() if v >= 0.8), None)
        print(f"\n  texts needed for 80% detection: "
              f"{need if need else 'more than 100'}")
        json.dump(dict(validation_gap=float(max(gaps)), grid=grid,
                       needed=need),
                  open(os.path.join(RES, f"requirements2_{which}.json"), "w"),
                  indent=1)
