"""
Fit HBayes and report, for every text, how much of its posterior came from the
data rather than from its own prior.

That last part is acceptance criterion (b), and it is the thing the v2
implementation lacked.  A hierarchical model with per-text priors will happily
return the prior when the likelihood is weak; the posterior is then a
restatement of what somebody already believed, printed with a standard
deviation that makes it look like a measurement.  Reporting the data's share of
posterior precision makes that visible instead of leaving it to be discovered.

The variance decomposition is here for the same reason.  A hierarchical model
can also fail in the other direction, by giving the nuisance terms enough
freedom to explain everything before the date term is consulted.  That failure
is invisible in the fit -- the ELBO drops, the posterior means move, nothing
errors -- and shows up only as a data share of zero.  decompose() reports how
much of the fitted structure each term carries, so the failure is named rather
than inferred.

Posterior standard deviations from the variational fit are computed here but are
NOT the intervals to report.  Mean-field variational inference cannot represent
posterior correlations and underestimates marginal variances; the source paper
for this design addressed that with bootstrap resampling rather than by trusting
the guide.  Intervals come from bootstrap.py.
"""
import os
import numpy as np
import jax
import jax.numpy as jnp
import numpyro
from numpyro.infer import SVI, Trace_ELBO, autoguide

import importlib.util as _ilu
_H = os.path.dirname(os.path.abspath(__file__))
_s = _ilu.spec_from_file_location("model", os.path.join(_H, "model.py"))
MODEL = _ilu.module_from_spec(_s); _s.loader.exec_module(MODEL)


def fit(d, prior_mu, prior_sd, steps=20000, lr=0.05, seed=0, date_lo=-600.0,
        date_hi=500.0, n_factor=6, warmup=0.05, ortho=True, date_center=None,
        tau_beta_fixed=None):
    """Adam under a cosine schedule, following the source paper's Section 3.2.

    The schedule and the step count are not cosmetic.  A first version of this
    ran 6000 steps of plain Adam at lr 0.01 and looked converged: the ELBO curve
    was flat to the eye and the posterior means were sensible.  The variational
    scales had barely left their initial value of 0.1, which made every text's
    posterior SD about a tenth of its prior SD and produced a data share of 0.99
    across the board.  That was not the data speaking; it was the optimizer not
    having arrived.  Raising the learning rate to 0.05 moved the median d_raw
    scale from 0.12 to 0.45 and changed the answer to criterion (b) completely.

    Anything reported from this function therefore has to be checked against a
    longer run.  convergence.py does that, and its finding is that the schedule
    below is itself the variable: decay_steps is tied to the total step count,
    so a short run is a different optimizer rather than an early stop of a long
    one.  Held-out correlation on Greek fold 0 ran +0.568 at 6k steps, +0.196 at
    12k and +0.355 at 24k before settling at +0.377 from 96k onward with a
    seed-to-seed SD of 0.004.  Use 96,000 steps or justify otherwise.
    """
    import optax
    from numpyro.optim import optax_to_numpyro
    sched = optax_to_numpyro(optax.adam(optax.warmup_cosine_decay_schedule(
        init_value=lr * 0.1, peak_value=lr, warmup_steps=int(warmup * steps),
        decay_steps=steps, end_value=lr * 0.01)))
    guide = autoguide.AutoNormal(MODEL.dating_model)
    svi = SVI(MODEL.dating_model, guide, sched, Trace_ELBO())
    res = svi.run(jax.random.PRNGKey(seed), steps,
                  jnp.array(d["feat"]), jnp.array(d["text_idx"]),
                  jnp.array(d["genre_idx"]), jnp.array(d["reg_idx"]),
                  jnp.array(d["reg_of_text"]),
                  jnp.array(prior_mu), jnp.array(prior_sd),
                  d["n_text"], d["n_genre"], d["n_reg"], d["n_feat"],
                  date_lo, date_hi, n_factor, ortho,
                  None if date_center is None else jnp.array(date_center),
                  tau_beta_fixed, progress_bar=False)
    params = res.params
    med = guide.median(params)
    # The variational posterior for d_raw, mapped back through the date
    # transform.  AutoNormal's "_auto_scale" param is already the constrained
    # standard deviation -- it is fed straight into dist.Normal(loc, scale) --
    # so it must not be exponentiated.  Doing so once made every posterior SD
    # larger than its prior SD and produced a data share of exactly zero for
    # every text, which read as a modeling failure and was an arithmetic one.
    loc = np.array(params["d_raw_auto_loc"])
    scale = np.array(params["d_raw_auto_scale"])
    dated = ~np.isnan(prior_mu)
    mu = np.where(dated, prior_mu, 0.5 * (date_lo + date_hi))
    sd = np.where(dated, prior_sd, (date_hi - date_lo) / np.sqrt(12.0))
    date = mu + sd * loc
    date_sd_vi = sd * scale
    return dict(date=date, date_sd_vi=date_sd_vi, beta=np.array(med["beta"]),
                med=med, losses=np.array(res.losses), params=params,
                prior_mu=prior_mu, prior_sd=prior_sd, n_factor=n_factor, ortho=ortho, date_center=date_center,
                date_lo=date_lo, date_hi=date_hi)


def data_share(out):
    """Fraction of each text's posterior precision contributed by the data.

    With a Gaussian prior and an approximately Gaussian posterior,
        1/var_post = 1/var_prior + I_data,
    so the data's share is 1 - var_post/var_prior.  A text whose share is near
    zero has been dated by its prior; whatever the posterior says about it is
    not a linguistic result and must not be quoted as one.
    """
    dated = ~np.isnan(out["prior_mu"])
    share = np.full(len(out["date"]), np.nan)
    vp = out["date_sd_vi"] ** 2
    v0 = out["prior_sd"] ** 2
    share[dated] = np.clip(1.0 - vp[dated] / v0[dated], 0.0, 1.0)
    return share


def decompose(out, d):
    """Variance carried by each term of the fitted mean, per passage-feature.

    Reported as raw variance contributions rather than a partition, because the
    terms are not orthogonal to one another in general -- only the factors are
    constrained, and only against date.  What matters is the comparison: if the
    text factors carry an order of magnitude more than the date term, the date
    term is decorative.
    """
    med = out["med"]
    beta = np.array(med["beta"])
    date = out["date"]
    O = lambda a: np.array(MODEL._orthogonalize(jnp.array(np.array(a)),
                                                jnp.array(beta)))
    ti, gi, ri = d["text_idx"], d["genre_idx"], d["reg_idx"]
    terms = {
        "genre    gamma[g,f]": O(med["gamma"])[gi],
        "register delta[r,f]": O(med["delta"])[ri],
        "date     beta[f]*d/100": beta * (date[ti] / 100.0)[:, None],
        "text     z[t,:] @ lam": (np.array(med["z"]) @ O(med["lam"]))[ti],
    }
    tau = np.array(med["tau_lam"])
    return {k: float(np.var(v)) for k, v in terms.items()}, tau


if __name__ == "__main__":
    import importlib.util as ilu
    s = ilu.spec_from_file_location("data", os.path.join(_H, "data.py"))
    DATA = ilu.module_from_spec(s); s.loader.exec_module(DATA)
    d = DATA.load_greek(os.path.join(_H, "data", "greek_chunks_500.csv"),
                        os.path.join(_H, "data", "greek_manifest.json"))
    out = fit(d, d["prior_mu"], d["prior_sd"])
    sh = data_share(out)
    var, tau = decompose(out, d)

    print(f"ELBO {out['losses'][-1]:.0f}\n")
    print("variance carried by each term of the fitted mean")
    for k, v in var.items():
        print(f"  {k:<26}{v:>10.4f}")
    print("  factor scales tau_lam      " +
          " ".join(f"{t:.3f}" for t in np.sort(tau)[::-1]))

    print(f"\n{'text':<30}{'prior':>7}{'sigma':>7}{'post':>7}{'moved':>8}"
          f"{'data share':>12}")
    order = np.argsort(out["prior_mu"])
    for i in list(order[:6]) + list(order[-6:]):
        print(f"{d['texts'][i][:29]:<30}{out['prior_mu'][i]:>7.0f}"
              f"{out['prior_sd'][i]:>7.0f}{out['date'][i]:>7.0f}"
              f"{out['date'][i]-out['prior_mu'][i]:>+8.0f}{sh[i]:>12.2f}")

    print(f"\nmedian data share of posterior precision: {np.nanmedian(sh):.2f}")
    print(f"texts where the data contributed < 10%: "
          f"{int((sh < 0.10).sum())} of {len(sh)}")
