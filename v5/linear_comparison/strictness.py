"""
Does the size of the archaizing displacement track how hard the author was
trying?  Exploratory, and declared as such.

The overall displacement across the fourteen Atticizers is -47 years with a
bootstrap interval of -284 to +22 -- not distinguishable from nothing.  But the
individual values are not scattered randomly.  The four largest early
displacements belong to Libanius (-231), Arrian (-225), Philostratus (-180) and
Cassius Dio (-179), and the two largest late ones to Plutarch's Lives (+193) and
Moralia (+171).  That ordering is not arbitrary: Libanius is among the most
rigidly Atticizing prose authors in Greek, Arrian wrote the Anabasis in
deliberate imitation of Xenophon and Thucydides, and Plutarch was criticized in
antiquity for writing an Atticizing koine rather than true Attic.

So the hypothesis is that displacement scales with the strictness of the
imitation, which would mean the method is sensitive to archaizing and the
overall null result is heterogeneity rather than blindness.

THE HONEST CAVEAT, up front: the strictness codes below are assigned by me,
after seeing the displacements.  They rest on standard descriptions of these
authors rather than on anything fitted, and the manifest notes recording them
were written before any of this was run -- but I still saw the numbers first.
This is therefore a hypothesis worth testing on a corpus where the coding is
done blind, not a test.  Nothing here is evidence.
"""
import os
import json
import importlib.util as ilu
import numpy as np

# This file lives one level down from the analysis tree; sibling
# modules resolve against the parent, not against this directory.
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 3 = rigid Atticism, the author is reproducing a dead register wholesale
# 2 = consistently Atticizing but with contemporary forms admitted
# 1 = Atticizing koine: elevated and classicizing, not an attempt at Attic
STRICTNESS = {
    "libanius_orations": 3,           # "among the most rigidly Atticizing"
    "arrian_anabasis": 3,             # imitation of Xenophon and Thucydides
    "philostratus_lives_sophists": 3,  # strongly Atticizing vocabulary, rhythm
    "aelius_aristides_sacred": 3,     # second-sophistic showpiece prose
    "lucian_true_history": 2,         # Atticizing with playful Koine intrusions
    "cassius_dio_roman": 2,           # "post-Classical forms apparent"
    "maximus_tyrius_orations": 2,
    "dio_chrysostom_orations": 2,
    "pausanias_description": 2,
    "dionysius_thucydides": 2,
    "dionysius_roman_antiquities": 2,
    "strabo_geography": 1,            # encyclopedic, not a stylistic programme
    "plutarch_lives": 1,              # "Atticizing koine"
    "plutarch_moralia": 1,
}


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


if __name__ == "__main__":
    res = json.load(open(os.path.join(H, "results", "displacement_greek.json")))
    rows = [(r["text"], STRICTNESS[r["text"]], r["displacement"], r["true"])
            for r in res["texts"]]
    rows.sort(key=lambda r: (-r[1], r[2]))

    print(f"{'text':<30}{'strictness':>11}{'true':>7}{'displacement':>14}")
    for t, s, dsp, tr in rows:
        print(f"{t[:29]:<30}{s:>11}{tr:>7.0f}{dsp:>+14.0f}")

    s = np.array([r[1] for r in rows], float)
    dsp = np.array([r[2] for r in rows], float)
    print(f"\nmedian displacement by strictness")
    for k in (3, 2, 1):
        v = dsp[s == k]
        print(f"  {k}  n={len(v)}  median {np.median(v):+7.0f} yr   "
              f"range {v.min():+.0f} to {v.max():+.0f}")

    r = spearman(s, dsp)
    rng = np.random.default_rng(0)
    null = np.array([spearman(rng.permutation(s), dsp) for _ in range(20000)])
    p = float((np.abs(null) >= abs(r)).mean())
    print(f"\nSpearman(strictness, displacement) = {r:+.3f}, "
          f"permutation p = {p:.4f}  (n = 14)")
    print("Exploratory only: the strictness codes were assigned after the")
    print("displacements were seen.  This is a hypothesis, not a result.")

    import json
    out = dict(spearman=float(r), perm_p=p, n=len(rows),
               by_strictness={str(k): dict(
                   n=int((s == k).sum()),
                   median=float(np.median(dsp[s == k])),
                   lo=float(dsp[s == k].min()),
                   hi=float(dsp[s == k].max())) for k in (3, 2, 1)},
               per_text={r_[0]: dict(strictness=int(r_[1]),
                                     displacement=float(r_[2])) for r_ in rows},
               exploratory=True)
    dst = os.path.join(H, "results", "strictness.json")
    json.dump(out, open(dst, "w"), indent=1)
    print(f"\nwrote {dst}")
