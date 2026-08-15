"""
How stable is a two-standard-deviation threshold estimated from five points?

The question is not rhetorical.  Jacobs (2016) reports five variation rates for
the non-standard he-locale, with mean 9.61% and standard deviation 11.37%, and
therefore a two-sigma threshold of 32.35%.  The observed rate is 32.37%, and the
paper concludes the result is statistically significant on a margin of 0.02
percentage points.

Saying "five points is too few" is an assertion.  This measures it.  Both the
mean and the standard deviation in mu + 2*sigma are themselves estimates from
those same five numbers, so the threshold has a sampling distribution, and the
relevant question is how wide it is relative to the 0.02 margin.

The individual rates are not published, only the two moments, so the five values
are redrawn from a normal with the reported mean and standard deviation.  That
assumption is favourable to the threshold: rates are bounded below at zero and a
sample whose sd exceeds its mean is visibly skewed, and skew inflates the
sampling variance of s rather than reducing it.  Whatever this reports is
therefore a lower bound on the instability.

This belongs to the paper's argument rather than to a dispute about one footnote.
The section it supports argues that reporting whether a threshold was crossed,
in place of an effect size with an interval, produces results that cannot be
compared or accumulated -- and the cleanest demonstration of that is a threshold
whose own interval is wide enough to swallow the finding.
"""
import json
import os
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))

MEAN, SD, N = 9.61, 11.37, 5
OBSERVED = 32.37
REPS = 200_000
SEED = 0


def main():
    rng = np.random.default_rng(SEED)
    x = rng.normal(MEAN, SD, size=(REPS, N))
    thr = x.mean(1) + 2 * x.std(1, ddof=1)

    point = MEAN + 2 * SD
    lo, hi = np.percentile(thr, [2.5, 97.5])
    clears = float((OBSERVED > thr).mean())

    print(f"  threshold as reported          {point:.2f}%")
    print(f"  sampling sd of that threshold  {thr.std(ddof=1):.2f} points")
    print(f"  95% interval                   {lo:.1f}% to {hi:.1f}%")
    print(f"  P(observed {OBSERVED}% clears it)   {clears:.2f}")
    print(f"\n  margin claimed                 "
          f"{OBSERVED - point:.2f} points")
    print(f"  ratio of margin to threshold sd "
          f"{(OBSERVED - point) / thr.std(ddof=1):.4f}")

    out = dict(source="Jacobs 2016, non-standard he-locale illustration",
               reported=dict(mean=MEAN, sd=SD, n=N, threshold=point,
                             observed=OBSERVED,
                             margin=round(OBSERVED - point, 2)),
               threshold_sampling=dict(sd=float(thr.std(ddof=1)),
                                       ci_lo=float(lo), ci_hi=float(hi),
                                       p_observed_clears=clears),
               reps=REPS, seed=SEED,
               assumption="five rates redrawn normal with the reported moments;"
                          " skew in bounded rates would widen this further")
    dst = os.path.join(H, "results", "threshold_stability.json")
    json.dump(out, open(dst, "w"), indent=1)
    print(f"\n  wrote {dst}")


if __name__ == "__main__":
    main()
