"""
Merge permutation draws from several machines into one null distribution.

The permutation is a pure function of its seed -- np.random.default_rng(seed) --
so two machines running the same seed produce the same shuffle of the anchors
and the same draw.  Pooling them without care would count one permutation twice
and inflate the sample the p-value rests on, which in a paper about statistical
rigour is not a mistake to make.

So this script does three things rather than one.

  dedupe      draws are keyed by seed.  A seed seen more than once contributes
              exactly one draw to the null.
  cross-check a seed that appears on two machines is a free reproducibility
              test: same input, same code, different hardware.  Agreement is
              reported, and disagreement is reported loudly, because it would
              mean the pipeline is not deterministic across platforms and the
              provenance section needs to say so.
  report      the pooled null, how many draws beat the real fit, and the
              smallest p the draw count supports.

Usage:

    python merge_nulls.py results/ /path/to/colab_1/ /path/to/colab_2/ ...

Any directory containing null_hb_perm*.json files will do; the real run is read
from whichever directory has null_hb_real.json.
"""
import os
import sys
import json
import glob
import numpy as np

# Relative, not absolute.  MAE is a quantity of order 300, so an absolute
# tolerance of 1e-6 demands agreement to eleven significant figures -- stricter
# than float64 arithmetic reordered by a different BLAS will ever give.  The
# first run of this check "failed" on three seeds whose values agreed to seven
# significant figures, which is agreement, not disagreement.
RTOL = 1e-5


def collect(dirs):
    draws, sources, conflicts = {}, {}, []
    real = None
    for d in dirs:
        rp = os.path.join(d, "null_hb_real.json")
        if real is None and os.path.exists(rp):
            real = json.load(open(rp))
            real["_from"] = d
        for p in sorted(glob.glob(os.path.join(d, "null_hb_perm*.json"))):
            seed = int(os.path.basename(p).split("perm")[1].split(".")[0])
            j = json.load(open(p))
            if seed in draws:
                a, b = draws[seed], j
                same = (abs(a["mae"] - b["mae"]) <= RTOL * abs(a["mae"])
                        and abs(a["corr"] - b["corr"]) <= RTOL)
                conflicts.append((seed, sources[seed], d, same, a, b))
            else:
                draws[seed] = j
                sources[seed] = d
    return real, draws, sources, conflicts


def main(dirs):
    real, draws, sources, conflicts = collect(dirs)
    if real is None:
        raise SystemExit("no null_hb_real.json found in any directory")
    if not draws:
        raise SystemExit("no permutation files found")

    mae = np.array([v["mae"] for v in draws.values()])
    cor = np.array([v["corr"] for v in draws.values()])
    n = len(draws)

    print(f"\n  sources: {len(dirs)}")
    per = {}
    for s, d in sources.items():
        per[d] = per.get(d, 0) + 1
    for d, k in sorted(per.items()):
        print(f"    {k:>4} unique draws from {d}")

    if conflicts:
        agree = sum(1 for c in conflicts if c[3])
        worst = max((abs(a["mae"] - b["mae"]) / abs(a["mae"])
                     for _, _, _, _, a, b in conflicts), default=0.0)
        print(f"\n  {len(conflicts)} repeated seed-pair(s) across machines; "
              f"{agree} agree to {RTOL:g} relative")
        print(f"  largest relative disagreement on MAE: {worst:.2e}")
        for seed, d1, d2, same, a, b in conflicts:
            if not same:
                print(f"    seed {seed:>3}  *** DISAGREE ***")
                print(f"      {d1}: MAE {a['mae']!r} corr {a['corr']!r}")
                print(f"      {d2}: MAE {b['mae']!r} corr {b['corr']!r}")
        if agree < len(conflicts):
            print("\n  Cross-platform determinism FAILS at this tolerance.")
        else:
            print("  Identical seeds reproduce across machines.")

    beat_mae = int((mae <= real["mae"]).sum())
    beat_cor = int((cor >= real["corr"]).sum())
    p_mae = (beat_mae + 1) / (n + 1)
    p_cor = (beat_cor + 1) / (n + 1)

    print(f"\n  real          MAE {real['mae']:>6.0f}   corr {real['corr']:+.3f}")
    print(f"  null (n={n})   MAE {np.median(mae):>6.0f} median, "
          f"{mae.min():.0f} to {mae.max():.0f}")
    print(f"                corr {np.median(cor):+.3f} median, "
          f"max {cor.max():+.3f}")
    print(f"\n  draws at least as good as the real fit:")
    print(f"    on MAE   {beat_mae}/{n}   p = {p_mae:.4f}")
    print(f"    on corr  {beat_cor}/{n}   p = {p_cor:.4f}")
    print(f"\n  (p uses the (b+1)/(n+1) form, which is the unbiased one for a "
          f"permutation test\n   and never reports p = 0 from a finite sample.)")

    gap = real["mae"] - mae.min()
    print(f"\n  margin: the best permutation trails the real fit by "
          f"{abs(gap):.0f} MAE-years")

    out = dict(n_unique=n, seeds=sorted(draws),
               real=dict(mae=real["mae"], corr=real["corr"]),
               null_mae=dict(median=float(np.median(mae)), min=float(mae.min()),
                             max=float(mae.max())),
               null_corr=dict(median=float(np.median(cor)),
                              max=float(cor.max())),
               beat_mae=beat_mae, beat_corr=beat_cor,
               p_mae=float(p_mae), p_corr=float(p_cor),
               duplicate_seeds=[c[0] for c in conflicts],
               duplicates_agree=all(c[3] for c in conflicts))
    dst = os.path.join(dirs[0], "null_hb_merged.json")
    json.dump(out, open(dst, "w"), indent=1)
    print(f"\n  wrote {dst}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["results"])
