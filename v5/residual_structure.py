"""
What is left over after date, genre and register -- and does it cluster by
author, or by literary form?

Plato's Republic and Laws are the two worst-fitting texts in the corpus, off by
+439 and +510 years in the same direction.  Two texts by one author failing
identically is not noise, and there are two competing explanations that the
corpus is too small to separate by adding a term for either: they are the only
two dialogues in it (n=2, so a dialogue genre level would fit Plato by
construction), and they are the only two texts by Plato (an author level with
mostly one member per author is a per-text offset wearing a label).

Neither has to be added to be tested.  If dialogue form or authorship leaves a
signature the model cannot explain, it will show up as correlation between the
two texts' residual profiles -- the part of each text's mean profile that
alpha, genre, register and the date term all fail to account for.  The corpus
has eight repeated authors, which is what lets author be told from form: if
same-author pairs are correlated across the board, it is authorship; if Plato
stands out among them, it is something particular to Plato, and dialogue is the
obvious candidate.

The residual deliberately excludes the text's own factor scores.  Those exist
precisely to soak up whatever is left, so including them would guarantee a
residual near zero and answer nothing.  What is measured here is what the
SHARED structure fails to explain, which is the thing the factors are being
asked to absorb.

Two similarity measures are reported for every pair, because they answer
different questions and the difference matters:

  Pearson correlation      do the two residual profiles rise and fall together
                           once each is centred on its own mean?
  Tucker congruence        are they the same vector up to scale, without
                           centring -- phi = <a,b> / (||a|| ||b||)?

Congruence is the stricter and more appropriate one for asking whether two
texts share a signature rather than merely covary, and it is the standard for
comparing loading profiles in the factor-analytic literature.  Both are given
so the conclusion does not rest on the choice.
"""
import os
import json
import importlib.util as ilu
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))


def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


DATA = _load("data")
FIT = _load("fit")
MODEL = _load("model")


def residual_profiles(d, out):
    """(n_text, n_feat) residual after alpha, genre, register and date.

    The text factor term is deliberately omitted; see the module docstring.
    """
    import jax.numpy as jnp
    med = out["med"]
    beta = np.array(med["beta"])
    O = lambda a: np.array(MODEL._orthogonalize(jnp.array(np.array(a)),
                                                jnp.array(beta)))
    alpha = np.array(med["alpha"])
    gamma = O(med["gamma"])
    delta = O(med["delta"])
    gidx = np.array([d["genres"].index(g) for g in d["genre_of_text"]])
    ridx = d["reg_of_text"]
    M, _ = DATA.text_means(d)
    date = out["date"]
    return (M - alpha - gamma[gidx] - delta[ridx]
            - np.outer(date / 100.0, beta))


def similarity(R):
    Rc = R - R.mean(1, keepdims=True)
    pear = np.corrcoef(Rc)
    n = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
    tuck = n @ n.T
    return pear, tuck


def author_of(d, manifest):
    man = {t["id"]: t for t in manifest}
    return np.array([man[t]["author"] for t in d["texts"]])


def pair_test(S, group, label, rng, n_perm=5000):
    """Are within-group pairs more similar than between-group pairs?"""
    iu = np.triu_indices(len(group), 1)
    same = (group[iu[0]] == group[iu[1]])
    v = S[iu]
    if same.sum() == 0:
        return None
    obs = v[same].mean() - v[~same].mean()
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(group)
        s = (p[iu[0]] == p[iu[1]])
        null[i] = v[s].mean() - v[~s].mean()
    p = float((null >= obs).mean())
    print(f"  {label:<26}{int(same.sum()):>4} pairs   "
          f"within {v[same].mean():+.3f}  between {v[~same].mean():+.3f}   "
          f"diff {obs:+.3f}   p = {p:.4f}")
    return dict(n=int(same.sum()), within=float(v[same].mean()),
                between=float(v[~same].mean()), diff=float(obs), p=p)


if __name__ == "__main__":
    #   python residual_structure.py fit      fit once and save the residuals
    #   python residual_structure.py test     the statistics, no JAX, seconds
    #
    # Split into two processes on purpose.  The single-process version was
    # killed silently twenty minutes in, with a block-buffered log that had not
    # yet been written, so the fit was lost along with any partial output.  The
    # fit now checkpoints to disk before anything else happens, and every print
    # flushes.
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    res = os.path.join(H, "results")
    manifest = json.load(open(os.path.join(H, "data", "greek_manifest.json")))
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))

    if mode == "fit":
        print("fitting", flush=True)
        steps = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
        out = FIT.fit(d, d["prior_mu"], d["prior_sd"], steps=steps)
        R = residual_profiles(d, out)
        np.save(os.path.join(res, "residuals.npy"), R)
        np.save(os.path.join(res, "resid_date.npy"), out["date"])
        print(f"saved residuals {R.shape}", flush=True)
        raise SystemExit

    R = np.load(os.path.join(res, "residuals.npy"))
    pear, tuck = similarity(R)
    auth = author_of(d, manifest)
    rng = np.random.default_rng(0)

    stats = {}
    for name, S in (("Pearson", pear), ("Tucker congruence", tuck)):
        print(f"\n{name}", flush=True)
        stats[name] = dict(
            author=pair_test(S, auth, "same author", rng, 5000),
            genre=pair_test(S, np.array([str(x) for x in d["genre_of_text"]]),
                            "same genre", rng, 5000),
            register=pair_test(S, np.array([str(x) for x in d["register"]]),
                               "same register", rng, 5000))

    iu = np.triu_indices(d["n_text"], 1)
    same = auth[iu[0]] == auth[iu[1]]
    v = tuck[iu]
    order = np.argsort(-v)
    rank = np.empty(len(v), int)
    rank[order] = np.arange(1, len(v) + 1)
    print(f"\nrepeated-author pairs, ranked among all {len(v)} pairs "
          f"(Tucker congruence)", flush=True)
    rows = []
    for k in np.where(same)[0]:
        a, b = iu[0][k], iu[1][k]
        rows.append((str(auth[a]), d["texts"][a], d["texts"][b], float(v[k]),
                     int(rank[k]), float(pear[a, b])))
    for a, t1, t2, val, rk, pr in sorted(rows, key=lambda r: r[4]):
        print(f"  {a[:20]:<22}{t1[:19]:<21}{t2[:19]:<21}"
              f"phi {val:+.3f}  r {pr:+.3f}  rank {rk}/{len(v)}", flush=True)

    np.save(os.path.join(res, "resid_tucker.npy"), tuck)
    np.save(os.path.join(res, "resid_pearson.npy"), pear)
    json.dump(dict(tests=stats, texts=d["texts"],
                   authors=[str(a) for a in auth],
                   pairs=[dict(author=a, t1=t1, t2=t2, tucker=val, rank=rk,
                               pearson=pr) for a, t1, t2, val, rk, pr in rows]),
              open(os.path.join(res, "residual_structure.json"), "w"), indent=1)
