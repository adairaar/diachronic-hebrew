"""
Is the model reading Plato as an Atticizer?

Plato's Republic and Laws are dated +439 and +510 years too late, and the
residual analysis showed the error is not something the model fails to explain --
the two texts share little residual signature.  The error lives along the date
axis itself, which means the model is confidently reading their Greek as late.

The hypothesis: Plato was the principal model for Atticism, so the features that
mark "Atticizing" in the imperial texts are features Plato originated.  A date
axis calibrated partly on imperial Atticizers would then place Plato among them.

The obvious test is circular and has to be avoided.  Scoring each classical text
by its similarity to the Atticizing group confounds two things, because the
Atticizers were themselves imitating classical Attic: a classical text can score
high either because the imitators copied it, or simply because it is classical
Attic and so are they.  Similarity to the Atticizing centroid cannot separate
those.

So the Atticizing direction is defined WITHIN the imperial period, where era is
held roughly constant:

    a = centroid(Atticizing texts) - centroid(imperial Koine texts)

Both groups are imperial -- Atticizing runs -20 to +360, Koine -160 to +315 --
so `a` is "what an imperial author did when he archaized", net of when he lived.
Projecting the seventeen classical ancient_Attic texts onto that direction asks
which of them the imitators actually resembled.  Nothing about the classical
texts enters the definition of `a`.

Three questions, in order of how much they would explain:

  1. How closely does `a` align with beta, the model's date axis?  If the
     archaizing direction is nearly parallel to the date direction, then ANY
     text that looks Atticizing gets read as late, and the Plato result is a
     special case of a general defect rather than a fact about Plato.
  2. Where do the two Plato texts rank among the seventeen classical texts on
     the Atticism score?  The hypothesis predicts top.
  3. Across those seventeen, does the Atticism score predict how late the model
     dates them?  This is the load-bearing one: it tests the mechanism on the
     whole classical group rather than resting on two texts.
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


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))

    if mode == "fit":
        out = FIT.fit(d, d["prior_mu"], d["prior_sd"], steps=12000)
        np.save(os.path.join(RES, "beta.npy"), np.array(out["med"]["beta"]))
        np.save(os.path.join(RES, "gamma.npy"),
                np.array(out["med"]["gamma"]))
        print("saved beta", flush=True)
        raise SystemExit

    beta = np.load(os.path.join(RES, "beta.npy"))
    gamma = np.load(os.path.join(RES, "gamma.npy"))
    M, _ = DATA.text_means(d)
    reg = np.array([str(x) for x in d["register"]])
    dates = d["prior_mu"].astype(float)
    gidx = np.array([d["genres"].index(g) for g in d["genre_of_text"]])

    # Genre is removed before anything else: the Atticizers span five genres and
    # the classical texts span five, and a raw centroid difference would carry
    # whatever genre imbalance exists between the two groups.
    import jax.numpy as jnp
    g_perp = np.array(MODEL._orthogonalize(jnp.array(gamma), jnp.array(beta)))
    Mg = M - g_perp[gidx]

    att = reg == "Atticizing"
    koine_imp = (reg == "Koine") & (dates > -160)
    classical = reg == "ancient_Attic"

    a = unit(Mg[att].mean(0) - Mg[koine_imp].mean(0))
    b = unit(beta)
    cos = float(a @ b)

    print(f"Atticizing direction from {int(att.sum())} Atticizing and "
          f"{int(koine_imp.sum())} imperial Koine texts")
    print(f"  cosine(archaizing direction, model date axis) = {cos:+.3f}")
    print(f"  angle = {np.degrees(np.arccos(np.clip(cos,-1,1))):.0f} degrees")
    if abs(cos) > 0.3:
        print("  the two directions are substantially aligned: looking")
        print("  Atticizing and looking early/late are near the same thing")
    else:
        print("  the two directions are close to independent")

    # Atticism score for the classical texts, centred on the classical group so
    # the score is "relative to other classical Attic", not "relative to Koine".
    idx = np.where(classical)[0]
    score = (Mg[idx] - Mg[idx].mean(0)) @ a
    err = {}
    for k in range(HO.FOLDS):
        p = os.path.join(RES, f"baseline_noreg_fold{k}.json")
        if os.path.exists(p):
            for r in json.load(open(p)):
                err[r["text"]] = r["est"] - r["truth"]

    print(f"\nAtticism score, the {len(idx)} classical ancient_Attic texts")
    print(f"{'text':<32}{'true':>7}{'score':>9}{'dating error':>14}")
    rows = []
    for rank, j in enumerate(np.argsort(-score), 1):
        i = idx[j]
        t = d["texts"][i]
        e = err.get(t)
        rows.append((t, float(dates[i]), float(score[j]),
                     None if e is None else float(e), rank))
        print(f"{t[:31]:<32}{dates[i]:>7.0f}{score[j]:>+9.3f}"
              f"{'' if e is None else f'{e:>+14.0f}'}")

    have = [r for r in rows if r[3] is not None]
    if len(have) > 4:
        s = np.array([r[2] for r in have])
        e = np.array([r[3] for r in have])
        rho = spearman(s, e)
        rng = np.random.default_rng(0)
        null = np.array([spearman(rng.permutation(s), e) for _ in range(20000)])
        p = float((np.abs(null) >= abs(rho)).mean())
        print(f"\nSpearman(Atticism score, dating error) over {len(have)} "
              f"classical texts = {rho:+.3f}, permutation p = {p:.4f}")
        print("positive means the more a classical text resembles what the")
        print("imperial Atticizers did, the later the model dates it")

    pl = [r for r in rows if r[0].startswith("plato")]
    print(f"\nPlato's rank on the Atticism score: " +
          ", ".join(f"{r[0]} {r[4]}/{len(rows)}" for r in pl))

    json.dump(dict(cosine=cos, rows=[dict(text=r[0], date=r[1], score=r[2],
                                          error=r[3], rank=r[4])
                                     for r in rows]),
              open(os.path.join(RES, "plato_atticism.json"), "w"), indent=1)
