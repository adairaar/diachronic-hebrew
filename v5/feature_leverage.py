"""
Which features are pushing Plato late, and how few of them are doing it?

The closed-form date recovery makes this exactly answerable rather than
approximately.  A held-out text's date is

    d = 100 * SUM_f w_f beta_f r_f  /  SUM_f w_f beta_f^2 ,   w_f = 1/sigma_f^2

with r_f the residual after the baseline, genre, register and the text's factor
scores.  That is a sum over features, so each feature's contribution to the
estimate is a number in years:

    c_f = 100 * w_f beta_f r_f / SUM_g w_g beta_g^2 ,     SUM_f c_f = d

No approximation and no attribution method to argue about -- the contributions
add up to the estimate by construction.

Two things get measured.

  Concentration.  If Plato's lateness is a tic -- one or two habits that happen
  to look like late Greek -- a handful of features should carry it, and Plato
  should be more concentrated than other texts.  If his whole profile leans
  late, the contributions will be as diffuse as anyone's.  Concentration is
  measured the same way for all 63 texts so Plato has something to be unusual
  against; a top-heavy feature list on its own means nothing, because the top of
  any ranked list is top-heavy.

  Removal.  Drop the k features that push a text latest, recompute, and see how
  far the estimate moves.  This is a diagnostic and not a refit: beta, sigma and
  the factor scores stay at the values fitted with all features, so it answers
  "how much of this estimate rests on these features" and not "what would the
  model say if it had never seen them".  Refitting without them is the follow-up
  if the answer here is interesting.

The comparison text throughout is Thucydides -- classical Attic, the same genre
as nothing else Plato is, dated by the model to within one year of the truth.
Whatever is wrong with Plato is not wrong with Thucydides, so the difference
between their contribution profiles is where to look.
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
FIT = _load("fit")
MODEL = _load("model")
HO = _load("holdout2")

PARAMS = os.path.join(RES, "leverage_params.npz")


def contributions(d, P):
    """(n_text, n_feat) contribution of each feature to each text's date."""
    import jax.numpy as jnp
    beta = P["beta"]
    O = lambda a: np.array(MODEL._orthogonalize(jnp.array(a), jnp.array(beta)))
    gamma, delta, lam = O(P["gamma"]), O(P["delta"]), O(P["lam"])
    sigma = np.exp(P["log_sigma"])
    w = 1.0 / sigma ** 2
    gidx = np.array([d["genres"].index(g) for g in d["genre_of_text"]])
    M, _ = DATA.text_means(d)
    r = (M - P["alpha"] - gamma[gidx] - delta[d["reg_of_text"]]
         - P["z"] @ lam)
    D = float((w * beta ** 2).sum())
    return 100.0 * (r * (w * beta)[None, :]) / D


def gini(x):
    """Concentration of |contribution| across features; 0 = flat, 1 = one feature."""
    v = np.sort(np.abs(x))
    n = len(v)
    return float((2 * np.arange(1, n + 1) - n - 1) @ v / (n * v.sum()))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))

    if mode == "fit":
        out = FIT.fit(d, d["prior_mu"], d["prior_sd"], steps=12000)
        m = out["med"]
        np.savez(PARAMS, **{k: np.array(m[k]) for k in
                            ("alpha", "beta", "gamma", "delta", "lam", "z",
                             "log_sigma")})
        print("saved parameters", flush=True)
        raise SystemExit

    P = dict(np.load(PARAMS))
    C = contributions(d, P)
    names = np.array(d["feature_names"])
    texts = d["texts"]
    truth = d["prior_mu"].astype(float)
    ti = {t: i for i, t in enumerate(texts)}
    M, _ = DATA.text_means(d)

    focus = ["plato_laws", "plato_republic", "thucydides_history",
             "xenophon_hellenica"]

    print("concentration of the date estimate across features (Gini of |c_f|)")
    g_all = np.array([gini(C[i]) for i in range(len(texts))])
    print(f"  all 63 texts: median {np.median(g_all):.3f}, "
          f"range {g_all.min():.3f} to {g_all.max():.3f}")
    for t in focus:
        i = ti[t]
        rank = int((g_all > g_all[i]).sum()) + 1
        print(f"  {t:<22}{g_all[i]:.3f}   rank {rank}/{len(texts)} "
              f"(1 = most concentrated)")

    print("\nfeatures pushing each text latest, with the text's own z-score")
    for t in focus:
        i = ti[t]
        print(f"\n  {t}   true {truth[i]:.0f}, estimate {C[i].sum():.0f}")
        top = np.argsort(-C[i])[:12]
        print(f"    {'feature':<22}{'years':>8}{'z in this text':>16}"
              f"{'beta':>9}")
        for f in top:
            print(f"    {names[f][:21]:<22}{C[i][f]:>+8.0f}{M[i][f]:>16.2f}"
                  f"{P['beta'][f]:>+9.3f}")
        cum = np.sort(C[i])[::-1].cumsum()
        need = int(np.searchsorted(cum, 0.5 * C[i][C[i] > 0].sum())) + 1
        print(f"    {need} features carry half of all the late pressure "
              f"(of {int((C[i] > 0).sum())} pushing late)")

    print("\nremoving the k features that push a text latest")
    print(f"  {'text':<22}{'true':>7}{'k=0':>8}{'k=5':>8}{'k=10':>8}"
          f"{'k=25':>8}{'k=50':>8}")
    for t in focus:
        i = ti[t]
        o = np.argsort(-C[i])
        vals = []
        for k in (0, 5, 10, 25, 50):
            keep = np.ones(len(names), bool)
            keep[o[:k]] = False
            vals.append(C[i][keep].sum())
        print(f"  {t:<22}{truth[i]:>7.0f}" + "".join(f"{v:>8.0f}" for v in vals))
    print("  (a diagnostic, not a refit: beta and sigma stay as fitted)")

    # the vocative, since it was the specific guess worth checking
    voc = [j for j, n in enumerate(names)
           if n in ("w_ω", "w_ὦ") or n.endswith("_ὦ") or "ὦ" in n]
    print(f"\nvocative particle features found: "
          f"{[names[j] for j in voc] if voc else 'none in the feature set'}")
    for j in voc:
        for t in focus:
            i = ti[t]
            rk = int((np.abs(C[i]) > abs(C[i][j])).sum()) + 1
            print(f"  {names[j]} in {t}: {C[i][j]:+.0f} yr, "
                  f"rank {rk}/{len(names)}, z {M[i][j]:+.2f}")

    json.dump(dict(
        gini={t: float(g_all[ti[t]]) for t in texts},
        top={t: [[str(names[f]), float(C[ti[t]][f])]
                 for f in np.argsort(-C[ti[t]])[:30]] for t in focus}),
        open(os.path.join(RES, "feature_leverage.json"), "w"), indent=1)
