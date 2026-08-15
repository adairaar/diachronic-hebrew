"""
The test that decides whether any of this can work: does the language track date
inside a single genre, on a corpus where the dates are known?

Greek is the right place to ask.  Sixty-three texts, dates fixed by biography
and historical record rather than by literary judgment, and every genre spanning
four to eight centuries -- so restricting to one genre does not collapse the
date range and does not answer the question by construction.

Across all genres at once, leave-one-text-out ridge reaches MAE 155 years
against a 211-year mean-date baseline.  Centring each text's profile within its
genre first destroys that entirely: MAE 218, correlation -0.013.  Either genre
is doing all the work, or the between-genre and within-genre signals are both
real and centring is too blunt.  Running the regression inside each genre
separately distinguishes those, because a genre-internal fit never sees a
between-genre contrast at all.

If dates are recoverable inside prose_history -- 24 texts spanning 755 years --
then chronology is separable from genre and a model that carries genre as a
parameter has something to find.  If they are not, then on this corpus the
apparent chronological signal is genre composition, and the same method applied
to Hebrew, where genre and hypothesized date are far more tightly confounded,
cannot be dating anything.
"""
import os
import importlib.util as ilu
import numpy as np

# This file lives one level down from the analysis tree; sibling
# modules resolve against the parent, not against this directory.
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(os.path.dirname(os.path.abspath(__file__)) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), n + ".py")) else H, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data")
REF = _load("reference_loto")


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    M, _ = REF.text_means(d)
    y = d["prior_mu"].astype(float)
    g = np.array([str(x) for x in d["genre_of_text"]])
    r = np.array([str(x) for x in d["register"]])

    # Everything printed is also stored.  The table this script produces is the
    # paper's validation table, and for one draft it existed only as stdout --
    # which meant its numbers could not be checked against anything.
    store = {}

    def block(label, keys, lab):
        print(f"\n{label}")
        print(f"{'subset':<22}{'n':>4}{'span':>7}{'baseline':>10}"
              f"{'ridge MAE':>11}{'corr':>8}")
        for k in keys:
            m = lab == k
            if m.sum() < 6:
                print(f"{k:<22}{m.sum():>4}   too few texts to cross-validate")
                store[k] = dict(n=int(m.sum()), skipped=True)
                continue
            yy = y[m]
            base = np.abs(yy - yy.mean()).mean()
            pred = REF.ridge_loto(M[m], yy)
            mae = np.abs(pred - yy).mean()
            corr = np.corrcoef(pred, yy)[0, 1]
            print(f"{k:<22}{m.sum():>4}{yy.max()-yy.min():>7.0f}"
                  f"{base:>10.0f}{mae:>11.0f}{corr:>8.3f}")
            store[k] = dict(n=int(m.sum()), span=float(yy.max() - yy.min()),
                            baseline=float(base), mae=float(mae),
                            corr=float(corr))

    block("within a single genre", sorted(set(g)), g)
    block("within a single register", sorted(set(r)), r)

    print("\nfor comparison, all 63 texts together")
    pred = REF.ridge_loto(M, y)
    print(f"{'all':<22}{63:>4}{y.max()-y.min():>7.0f}"
          f"{np.abs(y-y.mean()).mean():>10.0f}"
          f"{np.abs(pred-y).mean():>11.0f}{np.corrcoef(pred,y)[0,1]:>8.3f}")
    store["all texts"] = dict(n=int(len(y)), span=float(y.max() - y.min()),
                              baseline=float(np.abs(y - y.mean()).mean()),
                              mae=float(np.abs(pred - y).mean()),
                              corr=float(np.corrcoef(pred, y)[0, 1]))

    import json
    dst = os.path.join(H, "results", "within_genre.json")
    json.dump(store, open(dst, "w"), indent=1)
    print(f"\nwrote {dst}")
