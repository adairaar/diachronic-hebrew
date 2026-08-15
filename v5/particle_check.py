"""
Two directed checks on the particle hypothesis.

The feature-leverage run showed Plato's lateness is diffuse -- 42 features carry
half of it, his largest single contributor is worth four years, and he is LESS
concentrated than the corpus median while the perfectly-dated Thucydides is the
second most concentrated text of the 63.  So there is no tic.  But the top of
Plato's list was conspicuously particle-heavy (γε, που, οὖν, τε), and so was
Xenophon's (μέντοι, μέν, ἐπεί), and Xenophon is dated 121 years late too.

Check 1 -- do particles carry more than their share?  The particle set is fixed
before looking at the contributions, from the named morphosyntactic rates plus
the particle word-frequency features, and the same set is used for every text.
Its share of each text's late pressure is compared against random feature sets of
the same size, so "the top of a ranked list looks particle-heavy" cannot pass for
a result.

Check 2 -- is beta for the particles chronological, or is it a register contrast
wearing chronology's clothes?  Twenty-five Koine texts span -160 to +315, which
is 475 years inside a single register.  If a feature's beta reflects real
chronology, its value should track date WITHIN that group.  If beta instead comes
from the classical/Koine contrast -- classical Attic is particle-rich and Koine
is particle-poor, and classical Attic is also early -- then the within-Koine
correlation will be near zero while beta is large.  That is the inversion worth
finding: the model would be reading "many particles" as "not Koine", and since
Koine is where the corpus's late mass sits, converting that into "late".

Neither check needs a refit.  Both read the saved parameters.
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


DATA = _load("data")
FL = _load("feature_leverage")

# Fixed before looking at any contribution.  Greek particles as the grammars
# list them, in the corpus's unaccented feature spelling, plus the named rates
# that measure the same thing.
PARTICLE_WORDS = ["μεν", "δε", "γαρ", "ουν", "αν", "τε", "γε", "δη", "μεντοι",
                  "τοινυν", "γουν", "μην", "που", "αρα", "καιτοι", "δητα",
                  "περ", "τοι", "νυν", "ye"]
PARTICLE_RATES = ["men_rate", "de_rate", "gar_rate", "oun_rate", "an_rate",
                  "part_rate", "men_de_ratio", "goun_toinun_rate"]


def particle_mask(names):
    m = np.zeros(len(names), bool)
    for i, f in enumerate(names):
        if f in PARTICLE_RATES:
            m[i] = True
        elif f.startswith("w_") and f[2:] in PARTICLE_WORDS:
            m[i] = True
    return m


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


if __name__ == "__main__":
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    P = dict(np.load(FL.PARAMS))
    C = FL.contributions(d, P)
    names = np.array(d["feature_names"])
    texts = d["texts"]
    ti = {t: i for i, t in enumerate(texts)}
    M, _ = DATA.text_means(d)
    dates = d["prior_mu"].astype(float)
    reg = np.array([str(x) for x in d["register"]])
    beta = P["beta"]

    pm = particle_mask(names)
    print(f"particle features: {int(pm.sum())} of {len(names)} "
          f"({100*pm.mean():.1f}%)")
    print("  " + ", ".join(sorted(names[pm])) + "\n")

    # ---- check 1 -------------------------------------------------------
    rng = np.random.default_rng(0)
    focus = ["plato_laws", "plato_republic", "thucydides_history",
             "xenophon_hellenica", "herodotus_histories", "lysias_orations"]
    print("share of each text's LATE pressure carried by the particle set")
    print(f"  {'text':<22}{'share':>8}{'expected':>10}{'ratio':>8}{'p':>8}")
    for t in focus:
        i = ti[t]
        late = np.clip(C[i], 0, None)
        share = late[pm].sum() / late.sum()
        null = np.array([late[rng.permutation(len(names))[:int(pm.sum())]].sum()
                         / late.sum() for _ in range(20000)])
        print(f"  {t:<22}{share:>8.3f}{null.mean():>10.3f}"
              f"{share/null.mean():>8.2f}{(null >= share).mean():>8.4f}")

    # ---- check 2 -------------------------------------------------------
    koine = reg == "Koine"
    print(f"\nwithin-Koine chronology: {int(koine.sum())} texts, "
          f"{dates[koine].min():.0f} to {dates[koine].max():.0f} "
          f"({dates[koine].max()-dates[koine].min():.0f} years)")

    def within(mask):
        return np.array([spearman(M[mask, f], dates[mask])
                         for f in range(len(names))])

    r_koine = within(koine)
    r_all = within(np.ones(len(texts), bool))

    print(f"\n{'feature group':<22}{'mean beta':>11}{'corr(beta, r_all)':>19}"
          f"{'corr(beta, r_koine)':>21}")
    for label, m in (("particles", pm), ("all other features", ~pm)):
        print(f"  {label:<20}{beta[m].mean():>+11.4f}"
              f"{np.corrcoef(beta[m], r_all[m])[0,1]:>19.3f}"
              f"{np.corrcoef(beta[m], r_koine[m])[0,1]:>21.3f}")

    print(f"\n{'particle feature':<20}{'beta':>9}{'r all 63':>11}"
          f"{'r within Koine':>16}{'classical z':>13}{'Koine z':>10}")
    cl = reg == "ancient_Attic"
    for f in np.where(pm)[0]:
        print(f"{names[f]:<20}{beta[f]:>+9.3f}{r_all[f]:>11.2f}"
              f"{r_koine[f]:>16.2f}{M[cl, f].mean():>13.2f}"
              f"{M[koine, f].mean():>10.2f}")

    agree = np.sign(beta[pm]) == np.sign(r_koine[pm])
    print(f"\nparticle features whose beta agrees in sign with within-Koine "
          f"chronology: {int(agree.sum())} of {int(pm.sum())}")
    agree_o = np.sign(beta[~pm]) == np.sign(r_koine[~pm])
    print(f"the same for every other feature: "
          f"{int(agree_o.sum())} of {int((~pm).sum())} "
          f"({100*agree_o.mean():.0f}%)")

    json.dump(dict(
        particles=sorted(str(x) for x in names[pm]),
        beta_corr_all=float(np.corrcoef(beta[pm], r_all[pm])[0, 1]),
        beta_corr_koine=float(np.corrcoef(beta[pm], r_koine[pm])[0, 1])),
        open(os.path.join(RES, "particle_check.json"), "w"), indent=1)
