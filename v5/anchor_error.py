"""
What the floor becomes once the anchors themselves may be wrong.

Every number in this paper assumes that a book was composed when it says it was.
That assumption is the conservative one in a specific sense: it is the most
favourable to detection. If Amos was composed in the eighth century, its language
is eighth-century language and the anchor is right. If parts of it were written
later, the language is later than the anchor, and the estimator is being asked to
find a relationship between a text's language and a date that is not the date
that shaped it.

The field's own scholarship says this happens. Daniel is the uncontested case,
depicting the Babylonian and Persian courts while written in the Maccabean
crisis, and it is the reason our own manifest dates Daniel to 167 rather than to
the sixth century. Interpolation is the same problem in miniature and is claimed
for most of the prophetic books. Both errors run in one direction: a text may
present itself as earlier than it is, and essentially never as later.

So this script asks what the detection floor becomes under two models of anchor
error.

  symmetric     the attributed date is the true date plus Gaussian noise of a
                given width.  This is ordinary dating uncertainty, and it is
                the mild case.
  one-sided     a fraction of books were actually composed some number of years
                AFTER the date attributed to them, the rest being correct.
                This is pseudepigraphy and late interpolation, and it is the
                case the literature actually argues for.

The mechanics follow the real situation exactly.  A signal of amplitude A is
injected proportional to each book's TRUE composition date, because that is what
would have shaped its language.  The estimator is then fitted and scored against
the ATTRIBUTED date, because that is all a scholar has.  When the two agree the
procedure reduces to the paper's existing floor calculation.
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


DET = _load("detectability")
HD = _load("hebrew_data")
DATA = _load("data")

AMPS = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
REPS = 150


def run(M, y, rng, corrupt, amps=AMPS, reps=REPS):
    """corrupt(y_true, rng) -> y_attributed."""
    n, p = M.shape
    out, null = {}, None
    for a in amps:
        rhos = []
        for _ in range(reps):
            y_true = rng.permutation(y)
            y_attr = corrupt(y_true, rng)
            b = rng.normal(size=p)
            b /= np.linalg.norm(b)
            # language is shaped by the TRUE date; we only ever see y_attr
            Ms = M + a * np.outer(y_true / 100.0, b)
            rhos.append(DET.loo_rho(Ms, y_attr))
        rhos = np.array(rhos)
        out[a] = rhos
        if a == 0.0:
            null = rhos
    thr = float(np.percentile(null, 95))
    rates = {a: float((out[a] > thr).mean()) for a in amps}
    fl = next((a for a in amps if a > 0 and rates[a] >= 0.8), None)
    return rates, fl


def main():
    d = HD.load_hebrew(genres=("prophecy",), extra_units=())
    M, _ = DATA.text_means(d)
    y = np.asarray(d["prior_mu"], float)
    ok = ~np.isnan(y)
    M, y = M[ok], y[ok]
    print(f"{M.shape[0]} books, {M.shape[1]} features\n")

    MODELS = [("anchors exact", lambda t, r: t)]
    for s in (25, 50, 100):
        MODELS.append((f"symmetric noise, sd {s} yr",
                       lambda t, r, s=s: t + r.normal(0, s, size=len(t))))
    # one-sided: a fraction of books are actually LATER than attributed, which
    # is what pseudepigraphy and interpolation do.  y is CE-negative, so a later
    # composition is a larger (less negative) true date; the attributed date is
    # therefore the true date minus the displacement.
    for frac, shift in ((0.25, 100), (0.25, 200), (0.50, 100), (0.50, 200)):
        def c(t, r, frac=frac, shift=shift):
            m = r.random(len(t)) < frac
            return t - m * shift
        MODELS.append((f"{int(frac*100)}% of books {shift} yr later", c))

    rng = np.random.default_rng(0)
    print("  " + f"{'anchor model':<32}"
          + "".join(f"{a:>7.1f}" for a in AMPS[1:]) + f"{'floor':>8}")
    out = {}
    for name, corrupt in MODELS:
        rates, fl = run(M, y, rng, corrupt)
        out[name] = dict(rates={str(k): v for k, v in rates.items()},
                         floor=fl)
        row = "".join(f"{rates[a]:>7.0%}" for a in AMPS[1:])
        print(f"  {name:<32}{row}{(f'{fl:.1f}' if fl else '>5.0'):>8}")

    json.dump(out, open(os.path.join(RES, "anchor_error.json"), "w"), indent=1)
    print("\n  wrote results/anchor_error.json")


if __name__ == "__main__":
    main()
