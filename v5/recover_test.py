"""
Can the model recover a date relationship that is known to be there?

This is the test v4 never ran.  Synthetic passages are generated from known
feature slopes, known genre offsets and known text dates; half the texts are
given anchors with their own uncertainty and half are left undated.  If the
model cannot recover the undated ones, nothing it says about the Hebrew Bible
means anything.  If it can, then a failure on the real corpus is a statement
about the corpus rather than about the estimator -- which is the distinction
that took the whole of v4 to establish by other means.
"""
import numpy as np, jax, jax.numpy as jnp, numpyro
from numpyro.infer import SVI, Trace_ELBO, autoguide
import importlib.util as ilu, os
_h = os.path.dirname(os.path.abspath(__file__))
sp = ilu.spec_from_file_location("m", os.path.join(_h, "model.py"))
M = ilu.module_from_spec(sp); sp.loader.exec_module(M)

def main(seed=0, n_text=25, n_feat=60, n_genre=2, frac_informative=0.3):
    rng = np.random.default_rng(seed)
    dates = -rng.uniform(200, 760, n_text)
    gt = rng.integers(0, n_genre, n_text)
    beta_true = rng.normal(0, 1, n_feat) * (rng.random(n_feat) < frac_informative)
    gamma_true = rng.normal(0, 1.0, (n_genre, n_feat))
    rows, ti, gi = [], [], []
    for t in range(n_text):
        for _ in range(rng.integers(3, 15)):
            rows.append(gamma_true[gt[t]] + beta_true*(dates[t]/100.0)
                        + rng.normal(0, 0.5, n_feat))
            ti.append(t); gi.append(gt[t])
    pm = np.full(n_text, np.nan); ps = np.full(n_text, np.nan)
    anch = rng.choice(n_text, n_text//2, replace=False)
    pm[anch] = dates[anch] + rng.normal(0, 20, len(anch))
    ps[anch] = rng.choice([10., 30., 80.], len(anch))

    guide = autoguide.AutoNormal(M.dating_model)
    svi = SVI(M.dating_model, guide, numpyro.optim.Adam(0.02), Trace_ELBO())
    res = svi.run(jax.random.PRNGKey(seed), 4000, jnp.array(np.array(rows)),
                  jnp.array(ti), jnp.array(gi), jnp.array(pm), jnp.array(ps),
                  n_text, n_genre, n_feat, progress_bar=False)
    post = guide.median(res.params)
    d = np.array(post["date"]); b = np.array(post["beta"])
    held = [t for t in range(n_text) if np.isnan(pm[t])]
    return dict(rho=float(np.corrcoef(dates[held], d[held])[0, 1]),
                mae=float(np.abs(dates[held]-d[held]).mean()),
                beta_rho=float(np.corrcoef(b, beta_true)[0, 1]),
                shrunk=float(np.median(np.abs(b[beta_true == 0]))),
                kept=float(np.median(np.abs(b[beta_true != 0]))))

if __name__ == "__main__":
    r = main()
    print(f"undated texts recovered: rho {r['rho']:+.3f}, MAE {r['mae']:.0f} yr")
    print(f"feature slopes recovered: rho {r['beta_rho']:+.3f}")
    print(f"shrinkage: true-zero features |beta| {r['shrunk']:.3f}, "
          f"true-nonzero {r['kept']:.3f}")
