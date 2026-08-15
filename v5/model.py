"""
The HBayes dating model.

Hierarchical Bayesian regression of standardized feature rates on text date,
with genre entering as a parameter rather than as a screening step, and with
per-text date uncertainty carried explicitly.

Notation: HBayes is the method.  HB is the Hebrew Bible.

The structure follows Segado, Adair, Dange, Deng and Pritchard (2026), which
embeds a multi-dimensional nominal categories model in a hierarchical Bayesian
framework: item-category parameters share shrinkage priors governed by
higher-level hyperparameters, with half-Cauchy hyperpriors chosen so that
dimensions the data do not support are shrunk toward zero rather than removed by
hand.  Here the item-category parameters become feature parameters and the
latent student ability vector becomes a date plus a small number of nuisance
dimensions.

Three things about this structure matter, and each addresses a specific failure.

  Genre is a parameter, not a screen.  v4 could either keep the features that
  discriminate register, which confounds genre with date, or delete them, which
  discards chronological signal along with the confound.  Here gamma absorbs the
  register offset for each feature while beta estimates its date slope, and a
  feature that is purely register receives beta near zero from the shrinkage
  prior rather than from a threshold somebody chose.

  Passages within a text are not independent, so a text needs its own effect --
  but that effect must not be free.  The first draft of this model gave every
  text its own offset on every feature, u[t,f], which is 63 x 748 free
  parameters on 63 texts.  It fit each text's profile exactly and left the date
  term nothing to explain: variance from u was 0.216 against 0.025 from the date
  term, and the data contributed nothing to any posterior.  That is an
  identification failure, not a property of the corpus.  Here the text effect is
  a low-dimensional factor model, lambda[k,f] * z[t,k], with the same
  per-dimension half-Cauchy shrinkage the source paper uses on latent
  dimensionality: dimensions the data do not support collapse toward zero.

  The factor loadings are held orthogonal to beta in feature space.  Without
  that, a factor is free to align itself with chronology and re-absorb exactly
  the variance beta is supposed to explain -- the same failure as u, only
  subtler.  Worse, a text held out for validation has six free factor scores of
  its own, which is enough to reproduce whatever the date term would have said
  and leave its date unidentified.  Projecting the loadings off beta means the
  component of a text's profile lying along beta can only have come from its
  date.  This is the rotation fixing every latent-factor model needs; here the
  axis that gets fixed is the quantity of interest rather than an arbitrary one.

Nothing in this file reports an interval.  Mean-field variational inference
underestimates marginal posterior variances -- the reason the source paper used
fifty bootstrap resamples rather than the variational posterior -- so intervals
come from bootstrap.py and never from the fitted guide.
"""
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist


def _orthogonalize(lam, beta):
    """Project each factor loading onto the orthogonal complement of beta.

    lam is (n_factor, n_feat); beta is (n_feat,).  Both live in feature space,
    and this is where the constraint has to be imposed if a held-out text is
    ever to be dated.

    The reason is worth stating plainly, because the obvious alternative --
    constraining the factor scores z to be orthogonal to the dates across texts
    -- looks equivalent and is not.  A text's mean profile, after alpha and
    gamma are removed, is beta * d/100 + sum_k z[k] * lam[k].  When that text's
    prior is taken away, its d and its six z's are all free, so the profile has
    to be decomposed into a date part and a nuisance part using that text's data
    alone.  A constraint that couples texts to one another says nothing about
    that decomposition: with 6 free scores per text there is always a nuisance
    combination that reproduces whatever the date term would have produced, and
    the date is not identified.  Making the loadings orthogonal in feature space
    fixes it -- the component of the profile along beta can only have come from
    the date term, so d is read off directly.

    beta is not an arbitrary axis here.  It is pinned by the anchored texts,
    whose dates are held near their scholarly values by their own priors; beta
    is whatever direction in feature space moves with those dates.  The factors
    then take the rest.
    """
    b = beta / (jnp.sqrt(jnp.sum(beta ** 2)) + 1e-12)
    return lam - jnp.outer(lam @ b, b)


def dating_model(feat, text_idx, genre_idx, reg_idx, reg_of_text,
                 prior_mu, prior_sd,
                 n_text, n_genre, n_reg, n_feat, date_lo=-800.0, date_hi=-100.0,
                 n_factor=6, ortho_nuisance=True, date_center=None,
                 tau_beta_fixed=None):
    """
    feat       (n_pass, n_feat)  standardized feature rates
    text_idx   (n_pass,)         which text each passage belongs to
    genre_idx  (n_pass,)         which genre each passage belongs to
    reg_idx    (n_pass,)         which register each passage belongs to
    prior_mu   (n_text,)         scholarly date, negative = BCE, NaN if undated
    prior_sd   (n_text,)         that date's own uncertainty, NaN if undated
    n_factor                     nuisance dimensions; half-Cauchy shrinkage
                                 collapses the ones the data do not support

    A text with prior_sd NaN is dated by the language alone, under a flat prior
    across the corpus range.  That is how targets are treated, and how a
    held-out anchor must be treated -- otherwise the validation measures the
    prior rather than the model.
    """
    # ---- hyperpriors on every scale ------------------------------------
    # Half-Cauchy: heavy tails admit genuinely strong features, and the
    # non-vanishing density at the origin lets useless ones shrink away.
    # tau_beta_fixed removes beta from the shrinkage regime.  Under the
    # half-Cauchy, when within-register date variation is small and noisy --
    # which is exactly the case here -- the cheapest way to raise the ELBO is to
    # shrink beta toward zero and let the factors absorb the residual, so the
    # model declines to use the signal it is being asked to find.  Holding
    # tau_beta at a fixed value makes that route unavailable: beta must take a
    # position and be judged on it.
    tau_beta = (dist.HalfCauchy(1.0) if tau_beta_fixed is None else None)
    tau_beta = (numpyro.sample("tau_beta", tau_beta) if tau_beta_fixed is None
                else tau_beta_fixed)
    tau_gamma = numpyro.sample("tau_gamma", dist.HalfCauchy(1.0))
    tau_delta = numpyro.sample("tau_delta", dist.HalfCauchy(1.0))
    tau_alpha = numpyro.sample("tau_alpha", dist.HalfCauchy(1.0))

    # ---- feature-level parameters --------------------------------------
    with numpyro.plate("feat", n_feat):
        alpha = numpyro.sample("alpha", dist.Normal(0.0, tau_alpha))
        beta  = numpyro.sample("beta",  dist.Normal(0.0, tau_beta))
        log_sigma = numpyro.sample("log_sigma", dist.Normal(0.0, 0.5))

    with numpyro.plate("genre", n_genre, dim=-2):
        with numpyro.plate("feat_g", n_feat, dim=-1):
            gamma = numpyro.sample("gamma", dist.Normal(0.0, tau_gamma))

    with numpyro.plate("reg", n_reg, dim=-2):
        with numpyro.plate("feat_r", n_feat, dim=-1):
            delta = numpyro.sample("delta", dist.Normal(0.0, tau_delta))

    # ---- dates ----------------------------------------------------------
    # Anchors carry their own mean and their own uncertainty; the model may
    # move an anchor if the language argues with it, and by how much is a
    # result rather than a nuisance.
    dated = ~jnp.isnan(prior_mu)
    mu = jnp.where(dated, prior_mu, 0.5 * (date_lo + date_hi))
    sd = jnp.where(dated, prior_sd, (date_hi - date_lo) / jnp.sqrt(12.0))
    with numpyro.plate("text_d", n_text):
        d_raw = numpyro.sample("d_raw", dist.Normal(0.0, 1.0))
    d = numpyro.deterministic("date", mu + sd * d_raw)

    # ---- low-dimensional text effects, orthogonal to date ---------------
    # One shrinkage scale per dimension, as in the source paper's treatment of
    # latent dimensionality: unnecessary dimensions are shrunk toward zero
    # rather than chosen by hand.
    # n_factor = 0 drops the text effect entirely, leaving date and genre as the
    # only between-text terms.  That is not a degenerate case to be tolerated,
    # it is the control: the factors and the date term compete to explain the
    # same between-text variance, and turning them off says how much of the
    # date term's weakness they are responsible for.
    if n_factor > 0:
        with numpyro.plate("factor", n_factor):
            tau_lam = numpyro.sample("tau_lam", dist.HalfCauchy(1.0))

        with numpyro.plate("factor_l", n_factor, dim=-2):
            with numpyro.plate("feat_l", n_feat, dim=-1):
                lam = numpyro.sample("lam", dist.Normal(0.0, tau_lam[:, None]))

        with numpyro.plate("text_z", n_text, dim=-2):
            with numpyro.plate("factor_z", n_factor, dim=-1):
                z = numpyro.sample("z", dist.Normal(0.0, 1.0))

        text_effect = z @ _orthogonalize(lam, beta)      # (n_text, n_feat)
    else:
        text_effect = jnp.zeros((n_text, n_feat))

    # ---- likelihood ------------------------------------------------------
    # Genre and register are projected off beta for the same reason the factor
    # loadings are.  Register is the pressing case: every one of the 17
    # ancient_Attic texts falls between -440 and -310, so an unconstrained
    # register offset can reproduce "early" exactly and leave the date term
    # nothing to do.  Orthogonalized, delta carries only what register does to a
    # text that is NOT explained by when it was written, which is the thing it
    # was added to capture.  Genre gets the same treatment; its levels span 440
    # to 760 years each so the confound is milder, but the argument is identical.
    # ortho_nuisance decides where the between-register contrasts go, and it is
    # the whole experiment.  With it ON, genre and register cannot carry any
    # component along beta, so the date-aligned differences BETWEEN registers --
    # classical Attic is early and particle-rich, Koine is late and particle-poor
    # -- have nowhere to go but into beta.  The model then sorts texts into era
    # clusters and reports the cluster's position, which scores well and is not
    # dating: beta recovers within-Koine chronology at rho 0.04 against a
    # measurable 0.36.  With it OFF, delta absorbs the register offsets freely
    # and beta can only be estimated from date variation INSIDE a register.
    gamma_perp = _orthogonalize(gamma, beta) if ortho_nuisance else gamma
    delta_perp = _orthogonalize(delta, beta) if ortho_nuisance else delta

    # date_center is the within-register design.  Given a per-register central
    # date (a constant, computed from the anchored texts of that register only),
    # the date term sees d - dbar[r] rather than d, so beta can only be estimated
    # from date variation INSIDE a register.  delta then carries the register's
    # mean profile, which is where the between-register contrasts belong.
    #
    # The cost is explicit and is the point: a held-out text's estimate is its
    # register's central date plus a within-register displacement, so assigning a
    # text to a register imports that register's era as an assumption.  Stating
    # that in the model is better than having beta smuggle it in, which is what
    # the unmodified version does.
    scale = 100.0                      # dates in centuries, so beta is O(1)
    dd = d if date_center is None else d - date_center[reg_of_text]
    mean = (alpha
            + gamma_perp[genre_idx]
            + delta_perp[reg_idx]
            + beta * (dd[text_idx] / scale)[:, None]
            + text_effect[text_idx])
    numpyro.sample("x", dist.Normal(mean, jnp.exp(log_sigma)), obs=feat)
