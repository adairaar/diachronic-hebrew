"""
Turn the bound into a specification: how much corpus would it take?

The detectability floor said what these corpora can resolve.  The useful
inversion holds the effect fixed at the only diachronic signal anyone has
actually measured -- Greek's, about 0.7 standardized units per century -- and
asks how many anchored texts, over how long a span, are needed to see it eight
times out of ten.  That converts a negative result into a design number, which
is the one form in which this kind of finding is worth something to the people
who would have to act on it.

Growing a corpus in simulation needs care, because the easy way to do it makes
the answer too optimistic.  A synthetic text assembled from randomly drawn
chunks has no authorial character of its own, and authorship is the dominant
structure in both corpora -- it is what the model kept finding instead of
chronology.  Strip it out and the task becomes far easier than reality.  So a
synthetic text here is a REAL text's chunks, resampled with replacement to its
own length, carrying a newly assigned date.  Idiolect, topic, chunk count and
within-text variance all survive; only the date is new.  Beyond the number of
real texts available, texts are reused with different assigned dates, which is
still mildly optimistic because idiolects repeat, so every number below should
be read as a floor on the requirement rather than an estimate of it.

The augmentation is validated before it is trusted: at the sizes where real
subsampling is possible, the augmented curve has to match the real one.  If it
does not, the extrapolation is worthless and gets thrown away.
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

A_GREEK = 0.70          # the measured Greek per-century effect
REPS = 25


def synth_corpus(chunks_by_text, n_text, span, amp, rng, n_feat,
                 date_pool=None):
    """Build a corpus of n_text synthetic texts spanning `span` years.

    Dates are drawn from the REAL date distribution rescaled to the requested
    span, not spread evenly.  Even spacing was the first version and it failed
    validation badly -- 88% detection against 0% for a real subsample of the
    same size -- because uniformly spaced anchors give a regression far better
    leverage than the clustered, gap-ridden distributions real corpora have.
    Both of these corpora are clustered: Greek piles up in the 4th century BCE
    and the 2nd CE, Hebrew in the 8th-6th.  Simulating an even spread answers a
    question nobody is asking.
    """
    keys = list(chunks_by_text)
    if date_pool is None:
        dates = np.linspace(-span / 2, span / 2, n_text)
    else:
        dp = np.asarray(date_pool, float)
        dp = (dp - dp.min()) / max(dp.max() - dp.min(), 1e-9)   # to [0,1]
        dates = rng.choice(dp, n_text, replace=True) * span - span / 2
    b = rng.normal(size=n_feat)
    b /= np.linalg.norm(b)
    M = np.zeros((n_text, n_feat))
    for i in range(n_text):
        src = chunks_by_text[keys[rng.integers(len(keys))]]
        take = src[rng.integers(len(src), size=len(src))]
        M[i] = take.mean(0) + amp * (dates[i] / 100.0) * b
    return M, dates


def detection(chunks_by_text, n_text, span, amp, rng, n_feat, reps=REPS,
              date_pool=None):
    hits = 0
    nulls = []
    for _ in range(reps):
        M0, d0 = synth_corpus(chunks_by_text, n_text, span, 0.0, rng, n_feat,
                              date_pool)
        nulls.append(DET.loo_rho(M0, d0))
    thr = np.percentile(nulls, 95)
    for _ in range(reps):
        M, dts = synth_corpus(chunks_by_text, n_text, span, amp, rng, n_feat,
                              date_pool)
        hits += DET.loo_rho(M, dts) > thr
    return hits / reps, thr


def chunk_pool(d, mask_texts):
    """chunks grouped by text, for the texts selected."""
    out = {}
    for i in np.where(mask_texts)[0]:
        out[d["texts"][i]] = d["feat"][d["text_idx"] == i]
    return out


def frontier(pool, n_feat, label, rng, amp=A_GREEK, date_pool=None,
             ns=(10, 17, 24, 40, 60, 100), spans=(410, 755)):
    print(f"\n=== {label} ===")
    print(f"injected effect held at A = {amp:.2f} per century "
          f"(the measured Greek value)")
    print(f"  {'texts':>7}" + "".join(f"{f'span {s}':>12}" for s in spans))
    grid = {}
    for n in ns:
        row = []
        for s in spans:
            det, _ = detection(pool, n, s, amp, rng, n_feat,
                               date_pool=date_pool)
            row.append(det)
            grid[f"{n}_{s}"] = float(det)
        print(f"  {n:>7}" + "".join(f"{r:>12.0%}" for r in row))
    print("  cells are the fraction of replicates in which the signal is seen")
    return grid


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "greek"
    rng = np.random.default_rng(0)

    if which == "greek":
        d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                            os.path.join(H, "data", "greek_manifest.json"))
        g = np.array([str(x) for x in d["genre_of_text"]])
        pool = chunk_pool(d, g == "prose_history")
        nf = d["n_feat"]

        # --- validate the augmentation against real subsampling ---------
        M, _ = DATA.text_means(d)
        y = d["prior_mu"].astype(float)
        m = g == "prose_history"
        print("validation: augmented vs real, same size, same injected effect")
        print(f"  {'n':>4}{'real detection':>17}{'augmented':>12}")
        for n in (10, 14, 17, 24):
            real_rates, aug_rates = [], []
            for _ in range(6):          # several subsamples, not one
                idx = rng.choice(np.where(m)[0], min(n, int(m.sum())),
                                 replace=False)
                sp = y[idx].max() - y[idx].min()
                nl = [DET.loo_rho(M[idx], rng.permutation(y[idx]))
                      for _ in range(12)]
                thr = np.percentile(nl, 95)
                hits = 0
                for _ in range(12):
                    ys = rng.permutation(y[idx])
                    b = rng.normal(size=nf); b /= np.linalg.norm(b)
                    hits += DET.loo_rho(
                        M[idx] + A_GREEK * np.outer(ys/100.0, b), ys) > thr
                real_rates.append(hits / 12)
                a, _ = detection(pool, n, sp, A_GREEK, rng, nf, reps=12,
                                 date_pool=y[idx])
                aug_rates.append(a)
            print(f"  {n:>4}{np.mean(real_rates):>17.0%}"
                  f"{np.mean(aug_rates):>12.0%}")

        grid = frontier(pool, nf, "Greek prose_history", rng,
                        date_pool=y[m])
        json.dump(grid, open(os.path.join(RES, "requirements_greek.json"), "w"),
                  indent=1)
    else:
        d = HD.load_hebrew(genres=("prophecy",), extra_units=())
        ok = ~np.isnan(d["prior_mu"])
        pool = chunk_pool(d, ok)
        grid = frontier(pool, d["n_feat"], "Hebrew prophecy", rng,
                        date_pool=d["prior_mu"][ok])
        json.dump(grid, open(os.path.join(RES, "requirements_hebrew.json"), "w"),
                  indent=1)
