"""
Two Hebrew questions that can be asked before any dating claim is made.

1.  Can prophecy be dated within itself?  Seventeen books, 760 to 350 BCE,
    spanning all three registers, so a slope fitted here is not a register
    contrast in disguise.  Leave-one-book-out, scored against the baselines that
    use no language: the group mean and the group midpoint.  If this fails,
    nothing downstream is worth doing.

2.  What does a poem cost?  Lamentations is dated about 570 BCE on solid
    grounds and is the only text in the corpus labelled poetry rather than
    prophecy.  Dating it from a prophecy-trained model measures the genre
    transfer penalty directly -- the Hebrew analogue of the Atticizer test,
    where deliberate archaizing displaced Greek estimates by up to 200 years.
    n = 1, so this bounds nothing; it is a single known answer, and a large
    displacement would disqualify cross-genre transfer before it is used.

The Song of the Sea is estimated too, and it should be read as a diagnostic
rather than a date.  Its poem is 228 words against a 500-word chunk size, its
genre label is assigned by hand, and on Greek the group assignment supplied
essentially all of the apparent accuracy.  It is printed so the number is on the
record next to its own caveats rather than quoted later without them.

The estimator is the per-group linear fit that reached rho 0.40 on Greek, where
every global-beta model failed.  HBayes with per-genre slopes is the next step;
this is the measurement that says whether there is anything for it to find.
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


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def loo(M, y, cnt):
    """Leave-one-book-out, ridge with lambda chosen inside each fold."""
    pred = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.setdiff1d(np.arange(len(y)), [i])
        xm, ym = M[tr].mean(0), y[tr].mean()
        w, _ = WRL.ridge_dual(M[tr] - xm, y[tr] - ym)
        pred[i] = ym + (M[i] - xm) @ w
    return pred


if __name__ == "__main__":
    targets = ("SongSea_poem", "SongDeborah_poem", "SongMoses_poem")
    d = HD.load_hebrew(genres=("prophecy", "poetry"), extra_units=targets)
    M, cnt = DATA.text_means(d)
    y = d["prior_mu"].astype(float)
    gen = np.array([str(x) for x in d["genre_of_text"]])
    names = d["texts"]

    proph = np.where((gen == "prophecy") & ~np.isnan(y))[0]
    print(f"prophecy: {len(proph)} books, "
          f"{y[proph].min():.0f} to {y[proph].max():.0f}, "
          f"{int(cnt[proph].sum())} chunks\n")

    # ---- 1. can prophecy be dated within itself? -----------------------
    pred = loo(M[proph], y[proph], cnt[proph])
    base_mean = np.abs(y[proph] - y[proph].mean()).mean()
    print("leave-one-book-out inside prophecy")
    print(f"  {'ridge':<28}MAE {np.abs(pred-y[proph]).mean():>5.0f} yr   "
          f"corr {np.corrcoef(pred, y[proph])[0,1]:>+.3f}   "
          f"rho {spearman(pred, y[proph]):>+.3f}")
    print(f"  {'predict the group mean':<28}MAE {base_mean:>5.0f} yr")
    print(f"  {'slope of est on truth':<28}"
          f"{np.polyfit(y[proph], pred, 1)[0]:>9.2f}")

    print(f"\n  {'book':<16}{'true':>7}{'est':>7}{'err':>7}{'chunks':>8}")
    for k, i in enumerate(proph[np.argsort(y[proph])]):
        j = list(proph).index(i)
        print(f"  {names[i][:15]:<16}{y[i]:>7.0f}{pred[j]:>7.0f}"
              f"{pred[j]-y[i]:>+7.0f}{int(cnt[i]):>8}")

    # ---- 2. the genre transfer penalty ---------------------------------
    xm, ym = M[proph].mean(0), y[proph].mean()
    w, lam = WRL.ridge_dual(M[proph] - xm, y[proph] - ym)

    def place(i):
        return ym + (M[i] - xm) @ w

    lam_i = names.index("Lamentations")
    e = place(lam_i)
    b, a = np.polyfit(y[proph], pred, 1)
    expected = a + b * y[lam_i]
    print(f"\ngenre transfer, prophecy-trained model applied to poetry")
    print(f"  Lamentations   true {y[lam_i]:.0f}   est {e:.0f}   "
          f"raw error {e - y[lam_i]:+.0f}")
    print(f"  a prophecy book of that date would be placed at {expected:.0f}, "
          f"so the genre penalty is {e - expected:+.0f} yr")
    print("  n = 1.  This is one known answer, not an estimate of the penalty.")

    print(f"\narchaic poems, printed as diagnostics and not as dates")
    print(f"  {'unit':<20}{'est':>7}{'chunks':>8}{'words':>8}")
    rows = {}
    for t in targets:
        if t in names:
            i = names.index(t)
            rows[t] = float(place(i))
            print(f"  {t:<20}{rows[t]:>7.0f}{int(cnt[i]):>8}{'':>8}")
    print("  228-word poem against a 500-word chunk size; genre assigned by")
    print("  hand; on Greek the group assignment carried nearly all accuracy.")

    json.dump(dict(loo_mae=float(np.abs(pred - y[proph]).mean()),
                   loo_corr=float(np.corrcoef(pred, y[proph])[0, 1]),
                   baseline_mae=float(base_mean),
                   lamentations=dict(truth=float(y[lam_i]), est=float(e),
                                     penalty=float(e - expected)),
                   poems=rows),
              open(os.path.join(RES, "hebrew_probe.json"), "w"), indent=1)
