# Version 5: the HBayes dating model

Specification and running record. Notation: **HBayes** is the method; **HB** is
the Hebrew Bible.

Order of work, fixed at the outset: the model is built and validated on Greek,
where the dates are known, and only then applied to Hebrew, where they are the
question. Nothing about Hebrew appears below until the Greek section is
finished.

---

## 1. Where I was wrong about per-text priors

Per-text date priors are not the problem, and removing them would be a mistake.
Ezekiel's date is fixed by Babylonian synchronisms to within a decade; Joel's is
a judgment call spanning a century. Treating those as equally certain throws
away real information and mis-weights every fit that uses them. Per-text priors
with per-text σ, governed by a hyperprior, is the correct structure. That is the
whole point of the hierarchy.

The failure in the v2 implementation is narrower, and it is a **reporting**
failure rather than a modeling one. Its own output shows it:

| text | scholarly | posterior MAP | posterior SD | z |
|---|---|---|---|---|
| Amos | 760 | 759 | 18.7 | 0.04 |
| Hosea | 745 | 745 | 23.0 | −0.02 |
| Micah | 725 | 723 | 22.7 | 0.08 |

Median |z| across the training texts is 0.32 — the posterior sits a third of a
standard deviation from the prior mean. The model returns what it was told, with
a posterior SD of about twenty years, and nothing in the output distinguishes
the part contributed by the language from the part contributed by the prior. A
reader sees "dated to 759 ± 19" and reasonably concludes the language said so.

So v5 keeps per-text priors and adds the accounting that was missing. Every
estimate reports **what fraction of its posterior precision came from the
data**. Where that fraction is small, the number is a restatement of the prior
and is labeled as one.

---

## 2. The model

Following the hierarchical structure of Segado, Adair, Dange, Deng and Pritchard
(2026), with the MNCM's item–category parameters replaced by feature parameters
and the student ability vector replaced by a date plus a small number of
nuisance dimensions.

**Indices.** Passage *p*, belonging to text *t*(p), of genre *g*(p). Feature *f*.
Factor *k*, k = 1…K with K = 6.

**Observation.** For the standardized rate of feature *f* in passage *p*:

```
x[p,f]  ~  Normal( α[f] + γ[g(p),f] + β[f]·d[t(p)]/100 + Σ_k z[t(p),k]·λ⊥[k,f] ,  σ[f] )
```

**Text dates, with per-text uncertainty.**

```
d[t]  ~  Normal( m[t], s[t] )          anchors: scholarly date and its own σ
d[t]  ~  flat over the corpus range    targets and held-out texts
```

**Hierarchy over feature parameters.** Half-Cauchy hyperpriors on every scale, so
that features carrying no chronological information shrink toward zero rather
than being screened out by hand:

```
τ_β, τ_γ, τ_α  ~  HalfCauchy(1)
τ_λ[k]         ~  HalfCauchy(1)        one scale per factor
β[f]      ~  Normal(0, τ_β)            how strongly feature f tracks date
γ[g,f]    ~  Normal(0, τ_γ)            genre offset for feature f
α[f]      ~  Normal(0, τ_α)            baseline rate
λ[k,f]    ~  Normal(0, τ_λ[k])         factor loadings
z[t,k]    ~  Normal(0, 1)              factor scores
log σ[f]  ~  Normal(0, 0.5)
```

**Genre is a parameter, not a screen.** In v4 the only options were to keep
genre-carrying features, which confounds, or delete them, which discards signal.
Here γ absorbs the register effect while β estimates the chronological one, and
a feature that is purely register gets β ≈ 0 from the shrinkage prior rather
than from a hand-set threshold.

**The text effect has to be low-dimensional, and it has to be rotated.** Both of
these were learned the hard way and both are load-bearing.

The first draft gave each text its own offset on each feature, `u[t,f]`. On 63
texts that is 47,124 free parameters, and it fit every text's profile exactly:
variance carried by u was 0.216 against 0.025 for the date term, and the data
contributed nothing to any posterior. Replacing u with K = 6 factors under
per-dimension half-Cauchy shrinkage is the source paper's own device for letting
unnecessary dimensions collapse rather than choosing dimensionality by hand.

Shrinking the nuisance space is not enough by itself. A text held out for
validation has six free factor scores, which is more than enough to reproduce
whatever the date term would have said, so its date is not identified. The fix
is to fix the rotation against the axis of interest: **λ⊥[k,:] = λ[k,:] −
(λ[k,:]·β̂)β̂**, so the loadings are orthogonal to β in feature space. The
component of a text's mean profile lying along β can then only have come from
its date. β itself is not an arbitrary axis — it is pinned by the anchored
texts, whose dates are held near their scholarly values by their own priors.

The obvious alternative, constraining the factor scores z to be orthogonal to
the dates across texts, looks equivalent and is not: a constraint that couples
texts to one another says nothing about how a single held-out text's profile
splits into a date part and a nuisance part. Feature-space orthogonality was
worth 3× in the variance the date term carries (0.0095 → 0.0301).

---

## 3. Inference

Stochastic variational inference, mean-field normal, Adam under a warmup-cosine
schedule, following Section 3.2 of the source paper.

**Posterior SDs from the variational fit are not to be trusted or reported.**
Mean-field VI cannot represent posterior correlations and underestimates
marginal variances; the source paper used 50 bootstrap resamples rather than
relying on the variational posterior. Every interval in v5 comes from bootstrap
resampling over texts, not from the ELBO fit.

**Convergence is checked, not assumed.** 6000 Adam steps at lr 0.01 gave a flat
ELBO curve, sensible posterior means, and a data share of 0.99 for all 63 Greek
texts — which would have been reported as criterion (b) passing comfortably. It
was the variational scales sitting essentially at their initial value of 0.1.
Raising the learning rate to 0.05 moved the median date scale from 0.12 to 0.45
and changed the answer entirely. `converged.py` now requires every reported
quantity to be stable between a run and a run of twice the length.

---

## 4. Acceptance criteria, fixed in advance

No result is reported unless it clears all four.

**(a) The structural null, on the outputs.** Permute the anchor dates among texts
within genre, refit end to end, and re-estimate the targets. The reported target
posteriors must be distinguishable from the distribution of posteriors obtained
under permutation. v4 tested this on the ordering of anchors, where it passed,
and never on the target estimates, where it fails.

**(b) Prior/likelihood accounting.** For every text, report the fraction of
posterior precision contributed by the data. Any estimate below a threshold
declared in advance is reported as prior-dominated and not quoted as a
linguistic result.

**(c) Held-out validation with the prior removed.** When a text is held out, its
own informative prior is replaced by the flat range prior; otherwise the
validation measures the prior. The bar is not zero error — it is beating the
model-free baselines on the same texts.

**(d) Universality across independent subsets.** The recovered β vector must
reproduce across independent halves of the corpus, with chance correlation
deflated: r_adj = (r − r_chance)/(1 − r_chance).

---

## 5. Greek: where HBayes stands

Corpus: 63 texts, 6,447 passages of 500 words, 748 features, 5 prose genres,
4 registers, dates −440 to +360 CE.

Criterion (c), 7-fold, every held-out text's own prior replaced by the flat
range prior:

| | |
|---|---|
| MAE | 192 yr |
| median absolute error | 165 yr |
| bias | +27 yr |
| corr(estimate, truth) | 0.470 |
| slope of estimate on truth | 0.42 |
| guess the corpus midpoint | 213 yr |
| guess the anchor mean | 211 yr |

Better than the model-free baselines, and not by much. Two things about the
error distribution matter more than the average.

**The intervals the model reports are wrong by a factor of twelve.** Median
closed-form posterior SD is 11 years against a median error of 165. Passages
within a text are being counted as independent observations, which they are not.
A ±22-year interval built from that SD covers 5% of texts. Intervals come from
the held-out error distribution instead; those are calibrated out of fold
(50%→52%, 80%→79%, 95%→94%) and are ±165 / ±319 / ±413 years.

**The per-text errors are not uniformly bad, they are unstable.** Thucydides
comes out at −409 against a true −410. Plato's *Laws* comes out 510 years late.
The convergence study said the same thing and I did not follow it up at the
time: between a 12,000-step and a 24,000-step run of the identical fit, the
median text moved 25 years and the worst moved 271. Some coordinates are not
converged even at 24,000 steps. `seed_stability.py` refits one fold under
several seeds to separate optimizer noise from model error; until that is
settled, no per-text number here should be quoted.

## 6. What this will not fix

Stated now so it is not discovered later. The Hebrew corpus is twenty-five
anchored books with eight before the exile, one of which holds a third of the
early passages, and the archaic poems fall outside the anchored range. Greek has
63 texts with dates good to a decade and still yields a 155-year MAE. A
hierarchical model will represent thin evidence honestly — wide, prior-dominated
posteriors — but it cannot manufacture information that is not there. The likely
Hebrew outcome is defensible uncertainty rather than dates.

---

## 7. Layout

```
v5/
  MODEL.md              this document
  model.py              the numpyro model, declarative
  data.py               corpus loading; mask_dates() implements criterion (c)
  fit.py                SVI fit, data_share(), variance decomposition
  converged.py          optimizer convergence check
  holdout2.py           criterion (c), closed-form date recovery
  calibrate.py          intervals from held-out errors
  seed_stability.py     is a per-text estimate reproducible across seeds?
  null_hbayes.py        criterion (a)
  universality.py       criterion (d)                   [to write]
  results/
```

v4 stays where it is, untouched, in `hebrew/`, `greek/` and `methods_paper_v4/`.
