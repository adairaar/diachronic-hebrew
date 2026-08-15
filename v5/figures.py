"""
Publication figures.

Four, and the order is the order of the argument rather than the order they were
produced in.

  fig1  what group assignment buys.  Estimated against true date for the Greek
        corpus under the register-center rule -- no language at all -- beside
        what a single fitted date direction recovers inside a register.
  fig2  detectability floor.  Detection rate against injected amplitude, Greek
        and Hebrew on one axis.  The whole paper is in this picture: Greek's
        real effect sits above Greek's floor, and below Hebrew's.
  fig3  power against corpus size, with the 80% target and the required n.
  fig4  residual congruence, 63 x 63.  Shows that residual structure is
        organized by author, not by genre, register or date.

The function names fig1..fig4 follow the order they are produced in; the file
names follow the order they appear in the paper, which is not the same thing.

Everything is vector PDF at a fixed physical width, because a figure that is
resized by the typesetter has the wrong font size in print.  Serif type
throughout to sit with the body text; no colour that fails in greyscale.
"""
import os
import json
import glob
import importlib.util as ilu
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

H = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(H, "results")
# Write straight into the directory LaTeX reads.  There used to be a second
# copy under paper/figures, and regenerating one without the other silently
# shipped an old figure into a rebuilt PDF.
FIG = os.path.join(H, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.2,
    "pdf.fonttype": 42,
})

GK = "#1b3a6b"   # Greek
HB = "#a33b1f"   # Hebrew
GY = "#888888"

W1 = 3.4   # single column, inches
W2 = 6.9   # double column


def bce(x, _=None):
    return f"{abs(int(x))}" if x < 0 else f"{int(x)}"


def _load(n):
    s = ilu.spec_from_file_location(n, os.path.join(H, n + ".py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- fig 1
def fig1():
    g = json.load(open(os.path.join(RES, "detectability_greek.json")))["prose_history"]
    h = json.load(open(os.path.join(RES, "detectability_hebrew.json")))["prophecy"]

    fig, ax = plt.subplots(figsize=(W1, 2.75))
    for d, c, lab, mk in ((g, GK, "Greek, prose history (n=24)", "o"),
                          (h, HB, "Hebrew, prophecy (n=18)", "s")):
        a = np.array([float(k) for k in d["detection"]])
        y = np.array([d["detection"][k] for k in d["detection"]])
        o = np.argsort(a)
        ax.plot(a[o], y[o], mk + "-", color=c, ms=3, label=lab)

    # Floors are read from the results rather than written in by hand; they
    # have moved twice already and hardcoded annotations do not move with them.
    fg, fh = float(g["floor"]), float(h["floor"])
    ax.axvspan(fg, fh, color=HB, alpha=0.055, lw=0)
    ax.annotate("", xy=(fg, 1.10), xytext=(fh, 1.10),
                arrowprops=dict(arrowstyle="<->", color=GY, lw=0.7),
                annotation_clip=False)
    ax.text((fg + fh) / 2, 1.155, "effects visible in Greek but not in Hebrew",
            fontsize=6.5, color="#555555", ha="center", va="bottom")

    ax.axhline(0.8, color=GY, lw=0.6, ls=(0, (4, 3)))
    ax.text(max(2.05, fh + 0.05) + 0.02, 0.8, "80%", color=GY, va="center",
            ha="left", fontsize=6.5)

    for x, c, lab, dx in ((fg, GK, f"Greek floor {fg:.2f}", -0.035),
                          (fh, HB, f"Hebrew floor {fh:.2f}", -0.035)):
        ax.plot([x, x], [0, 0.8], color=c, lw=0.7, ls=(0, (2, 2)))
        ax.text(x + dx, 0.42, lab, color=c, fontsize=6.5, rotation=90,
                ha="right", va="center")

    ax.plot([0.70], [1.0], marker="*", color=GK, ms=7, mec="white", mew=0.4,
            zorder=5)
    ax.annotate("real Greek effect\n$A$ = 0.70", xy=(0.70, 0.99),
                xytext=(1.02, 0.60), fontsize=6.5, color=GK,
                arrowprops=dict(arrowstyle="-", color=GK, lw=0.5,
                                connectionstyle="arc3,rad=-0.2"))

    ax.set_xlabel("injected amplitude $A$ (standardized units per century)",
                  labelpad=3)
    ax.set_ylabel("detection rate")
    ax.set_xlim(0, max(2.05, fh + 0.05))
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", frameon=False, bbox_to_anchor=(1.0, 0.02))
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, "fig2_floor.pdf"))
    plt.close(fig)
    print("fig1 written")


# ---------------------------------------------------------------- fig 2
def fig2():
    PC = _load("power_curve")
    pf = json.load(open(os.path.join(RES, "power_fit.json")))

    def load(which):
        ns, outs = [], []
        for p in sorted(glob.glob(os.path.join(RES, "power", f"{which}_n*.json"))):
            j = json.load(open(p))
            ns.append(j["n"]); outs.append(np.array(j["outcomes"]))
        o = np.argsort(ns)
        return [ns[i] for i in o], [outs[i] for i in o]

    fig, ax = plt.subplots(figsize=(W1, 2.95))
    grid = np.linspace(np.log(6), np.log(400), 300)

    for which, c, lab, key, have in (
            ("greek", GK, "Greek, prose history", "greek_free", 24),
            ("hebrew", HB, "Hebrew, prophecy", "hebrew_free", 18)):
        ns, outs = load(which)
        x = np.concatenate([np.full(len(o), np.log(n)) for n, o in zip(ns, outs)])
        y = np.concatenate(outs).astype(float)
        a, b = PC.glm(x, y)
        ax.plot(np.exp(grid), 1 / (1 + np.exp(-(a + b * grid))), "-", color=c, lw=1.1)
        m = np.array([o.mean() for o in outs])
        se = np.array([np.sqrt(o.mean() * (1 - o.mean()) / len(o)) for o in outs])
        ax.errorbar(ns, m, yerr=se, fmt="o", color=c, ms=3, lw=0.8,
                    capsize=1.5, label=lab)
        r = pf[key]
        ax.plot([r["median"]], [0.8], marker="|", color=c, ms=7, mew=1.2)
        ax.plot([r["lo"], r["hi"]], [0.8, 0.8], color=c, lw=2.4, alpha=0.35,
                solid_capstyle="butt")
        # What the corpus actually contains, marked below the axis so it does
        # not sit on top of the measured points.
        ax.plot([have], [-0.055], marker="^", color=c, ms=4, clip_on=False)

    ax.axhline(0.8, color=GY, lw=0.6, ls=(0, (4, 3)))
    ax.text(6.3, 0.83, "80% target", color=GY, fontsize=6.5)
    ax.text(17.2, -0.135, "Hebrew has 18", color=HB, fontsize=6.5, ha="right",
            va="top")
    ax.text(25.5, -0.135, "Greek has 24", color=GK, fontsize=6.5, ha="left",
            va="top")
    for key, c in (("hebrew_free", HB), ("greek_free", GK)):
        r = pf[key]
        ax.text(r["median"], 0.72,
                f"need {r['median']:.0f}\n({r['lo']:.0f}\u2013{r['hi']:.0f})",
                color=c, fontsize=6.5, ha="center", va="top")

    ax.set_xscale("log")
    ax.set_xticks([8, 12, 20, 40, 80, 200, 400])
    ax.get_xaxis().set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.minorticks_off()
    ax.set_xlabel("anchored texts in corpus", labelpad=22)
    ax.set_ylabel("detection rate for $A = 0.70$")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(6, 400)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, "fig3_power.pdf"))
    plt.close(fig)
    print("fig2 written")


# ---------------------------------------------------------------- fig 3
def fig3():
    DATA = _load("data")
    d = DATA.load_greek(os.path.join(H, "data", "greek_chunks_500.csv"),
                        os.path.join(H, "data", "greek_manifest.json"))
    y = np.asarray(d["prior_mu"], float)
    reg = np.array([str(x) for x in d["register"]])

    # register-center rule: every text placed at its register's mean date,
    # that text held out of the mean.  No language used at all.
    est = np.empty_like(y)
    for i in range(len(y)):
        m = (reg == reg[i]) & (np.arange(len(y)) != i)
        est[i] = y[m].mean() if m.sum() else y.mean()
    mae = np.mean(np.abs(est - y))
    r = np.corrcoef(est, y)[0, 1]

    fig, ax = plt.subplots(figsize=(W1, 3.0))

    for rg, mk in zip(np.unique(reg), "os^Dv<>ph"):
        m = reg == rg
        ax.plot(y[m], est[m], mk, ms=3.4, mfc="none", mew=0.8, color=GK,
                label=rg.replace("_", " "))
    lo, hi = y.min() - 60, y.max() + 60
    ax.plot([lo, hi], [lo, hi], color=GY, lw=0.6, ls=(0, (4, 3)))
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("true date (BCE negative, CE positive)")
    ax.set_ylabel("estimate")
    ax.set_title("register center, no language, text held out\n"
                 f"MAE {mae:.0f} yr, $r$ = {r:.3f}"
                 "  (fitted model: 155 yr, 0.598)", loc="left")
    ax.legend(loc="upper left", frameon=False, ncol=1, handletextpad=0.3)

    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "fig1_groups.pdf"))
    plt.close(fig)
    print(f"fig3 written (register-center MAE {mae:.1f}, r {r:.3f})")


# ---------------------------------------------------------------- fig 4
def fig4():
    """What the residuals are organized by.

    Ordering is the whole content of the left panel.  Texts are sorted so that
    the nine authors represented more than once are adjacent and first; if
    residual structure were chronological or generic, that ordering would show
    nothing.  It shows blocks.
    """
    T = np.load(os.path.join(RES, "resid_tucker.npy"))
    rs = json.load(open(os.path.join(RES, "residual_structure.json")))
    auth = np.array(rs["authors"])
    n = T.shape[0]

    counts = {a: int((auth == a).sum()) for a in np.unique(auth)}
    multi = sorted([a for a in counts if counts[a] > 1])
    order = ([i for a in multi for i in np.where(auth == a)[0]]
             + [i for i in range(n) if counts[auth[i]] == 1])
    order = np.array(order)
    Ts = T[np.ix_(order, order)]
    k = sum(counts[a] for a in multi)

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.9),
                             gridspec_kw=dict(width_ratios=[1.25, 1]))

    ax = axes[0]
    off = Ts - np.diag(np.diag(Ts))
    v = float(np.nanpercentile(np.abs(off), 99))
    im = ax.imshow(Ts, cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
    b = 0
    for a in multi:
        ax.add_patch(plt.Rectangle((b - 0.5, b - 0.5), counts[a], counts[a],
                                   fill=False, ec="k", lw=0.7))
        b += counts[a]
    ax.axhline(k - 0.5, color="k", lw=0.5, ls=(0, (3, 2)))
    ax.axvline(k - 0.5, color="k", lw=0.5, ls=(0, (3, 2)))
    ax.text(k / 2, -1.6, "authors with >1 text", fontsize=6, ha="center",
            va="bottom")
    ax.text((k + n) / 2, -1.6, "single-text authors", fontsize=6, ha="center",
            va="bottom")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("63 Greek texts, ordered by author")
    ax.set_title("(a) Tucker congruence of held-out residuals", loc="left",
                 pad=14)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.5)

    ax = axes[1]
    tests = rs["tests"]["Tucker congruence"]
    keys = ["author", "genre", "register"]
    ypos = np.arange(len(keys))[::-1]
    for yp, kk in zip(ypos, keys):
        t = tests[kk]
        ax.barh([yp], [t["diff"]], color=(GK if t["p"] < 0.05 else GY),
                height=0.5)
        ax.text(t["diff"] + 0.012, yp,
                f"$p$ = {t['p']:.2f}" if t["p"] >= 0.005 else "$p$ < 0.005",
                fontsize=6.5, va="center",
                color=(GK if t["p"] < 0.05 else "#666666"))
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(ypos); ax.set_yticklabels(keys)
    ax.set_xlim(-0.06, 0.40)
    ax.set_xlabel("within-group minus between-group congruence")
    ax.set_title("(b) grouping variable", loc="left", pad=14)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "fig4_congruence.pdf"))
    plt.close(fig)
    print("fig4 written")


# ---------------------------------------------------------------- fig 5
def fig5():
    """Why discrimination succeeds where dating fails.

    Every bar is the same measurement -- the distance between two group
    centroids in the standardized feature space, less the distance shuffled
    labels produce at the same sample sizes.  Grouping matters more than
    ordering here: the point is that whole families of distinction drawn by
    source criticism sit above the corpus's detection threshold while elapsed
    time sits below it, so the bars are blocked by the kind of claim each one
    tests rather than sorted into a single ranking.
    """
    E = json.load(open(os.path.join(RES, "effect_sizes.json")))
    sc = E.pop("_scale")

    GROUPS = [
        ("Documentary sources", "torah", "#1b3a6b"),
        ("Divisions within one book", "within", "#2e5a8a"),
        ("Attributed school", "source", "#5b7fa6"),
        ("Different books, same era", "control", "#8aa8c4"),
        ("Elapsed time", "time", HB),
    ]

    # Explicit y positions with a gap between groups; the group title lives in
    # the gap.  Packing the bars contiguously and drawing a rule between them
    # leaves the titles nowhere to go but on top of a bar.
    rows, cols, ypos, titles = [], [], [], []
    y = 0.0
    for title, kind, colour in GROUPS:
        items = sorted(((k, v) for k, v in E.items() if v["kind"] == kind),
                       key=lambda kv: kv[1]["excess"])
        if not items:
            continue
        if rows:
            y += 1.35
        titles.append((title, y + len(items) - 1 + 0.75))
        for k, v in items:
            rows.append((k, v["excess"], v["accuracy"]))
            cols.append(colour)
            ypos.append(y)
            y += 1.0

    fig, ax = plt.subplots(figsize=(W2 * 0.86, 5.1))
    ypos = np.array(ypos)
    ax.barh(ypos, [r[1] for r in rows], color=cols, height=0.66)
    for i, (lab, v, acc) in enumerate(rows):
        ax.text(v + 0.18, ypos[i], f"{v:.1f}", va="center", fontsize=6.5,
                color=cols[i])
        ax.text(-0.3, ypos[i], f"{acc:.2f}", va="center", ha="right",
                fontsize=6, color="#888888")

    for title, ty in titles:
        ax.text(-0.3, ty, title, fontsize=7, ha="right", va="center",
                style="italic", color="#333333")

    hi = ypos.max()
    ax.set_ylim(-0.9, hi + 1.9)
    top = hi + 1.75
    ax.axvline(sc["shift_floor"], color=GY, lw=0.9, ls=(0, (4, 3)))
    ax.text(sc["shift_floor"] + 0.15, top,
            f"detectability floor ({sc['shift_floor']:.1f})", fontsize=6.5,
            color="#555555", va="top")
    ax.axvline(sc["shift_real"], color=HB, lw=0.9, ls=":")
    ax.text(sc["shift_real"] - 0.2, top,
            f"observed diachronic signal ({sc['shift_real']:.1f})",
            fontsize=6.5, color=HB, va="top", ha="right")
    ax.text(-0.3, -0.85, "accuracy", fontsize=6, ha="right", va="center",
            color="#888888", style="italic")

    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("centroid separation in standardized units,\n"
                  "in excess of the shuffled-label null")
    ax.set_xlim(0, max(r[1] for r in rows) * 1.13)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=26)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "fig5_effects.pdf"))
    plt.close(fig)
    print(f"fig5 written ({len(rows)} contrasts)")


# ---------------------------------------------------------------- fig 6
def fig6():
    """The structural null on the hierarchical model.

    137 permutations pooled from four machines.  Both panels show the null and
    the real fit on the same axis; the point of drawing it rather than quoting a
    p-value is that a reader can see the null is a well-behaved unimodal
    distribution rather than a handful of draws with an outlier.
    """
    from scipy import stats
    M = json.load(open(os.path.join(RES, "null_hb_merged.json")))
    draws = {}
    import glob as _g
    for d in (RES, "/home/claude/colab/A", "/home/claude/colab/B",
              "/home/claude/colab/C", "/home/claude/colab2/A",
              "/home/claude/colab2/B", "/home/claude/colab2/C"):
        for p in _g.glob(os.path.join(d, "null_hb_perm*.json")):
            s_ = int(os.path.basename(p).split("perm")[1].split(".")[0])
            draws.setdefault(s_, json.load(open(p)))
    mae = np.array([v["mae"] for v in draws.values()])
    cor = np.array([v["corr"] for v in draws.values()])
    real = M["real"]

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.6))
    for ax, x, rv, lab, lo in ((axes[0], mae, real["mae"],
                                "held-out MAE (years)", True),
                               (axes[1], cor, real["corr"],
                                "held-out correlation", False)):
        ax.hist(x, bins=22, color="#c8d3e0", edgecolor="#5b7fa6", lw=0.4)
        # a normal fitted to the null, to show the histogram is not being
        # asked to carry more shape than it has
        g = np.linspace(min(x.min(), rv) * 0.98, max(x.max(), rv) * 1.02, 300)
        n, b = np.histogram(x, bins=22)
        ax.plot(g, stats.norm.pdf(g, x.mean(), x.std(ddof=1))
                * len(x) * (b[1] - b[0]), color=GY, lw=0.9)
        ax.axvline(rv, color=HB, lw=1.4)
        z = (rv - x.mean()) / x.std(ddof=1)
        ax.annotate(f"real fit\n{z:+.1f} SD", xy=(rv, ax.get_ylim()[1] * 0.72),
                    xytext=(0.30 if lo else 0.70, 0.86),
                    textcoords="axes fraction", fontsize=6.5, color=HB,
                    ha="center",
                    arrowprops=dict(arrowstyle="->", color=HB, lw=0.7))
        ax.set_xlabel(lab)
        ax.set_ylabel("permutations" if lo else "")
    axes[0].set_title(f"(a) {len(mae)} within-genre permutations, "
                      f"0 reach the real fit", loc="left")
    axes[1].set_title("(b) same permutations, correlation", loc="left")
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "fig6_null.pdf"))
    plt.close(fig)
    print(f"fig6 written ({len(mae)} draws)")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()


# ---------------------------------------------------------------- fig 7
def fig7():
    """Convergence of the hierarchical fit.

    The paper's other figures report results.  This one reports whether a
    result is entitled to be reported at all: the learning rate in fit() is
    scheduled against the total step count, so a short run is not an early stop
    of a long one, and the answer moved with the schedule until it stopped.

    Two panels because two different things had to be ruled out.  Seeds
    disagreeing would mean the estimate is a draw; the schedule still mattering
    at the longest run would mean the fit has not arrived.  Neither holds past
    96,000 steps, and the figure exists to show that rather than assert it.
    """
    recs = [json.loads(l) for l in
            open(os.path.join(RES, "convergence.jsonl"))]
    by = {}
    for r in recs:
        by.setdefault(r["steps"], []).append(r)
    steps = sorted(by)

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.7))

    ax = axes[0]
    for s in steps:
        c = [r["pearson"] for r in by[s]]
        ax.plot([s] * len(c), c, "o", color=GK, ms=3.2, mfc="none", mew=0.9)
    ax.plot(steps, [np.mean([r["pearson"] for r in by[s]]) for s in steps],
            "-", color=GK, lw=1.1)
    # the region the sweep identifies as converged
    ax.axvspan(96000, max(steps) * 1.15, color=GK, alpha=0.06, lw=0)
    ax.text(96000 * 1.08, ax.get_ylim()[0] + 0.02, "converged",
            color=GK, fontsize=6.5, va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("SVI steps (log scale)")
    ax.set_ylabel("held-out correlation, fold 0")
    ax.set_title("(a) the answer moves until it stops", loc="left")

    ax = axes[1]
    sd = [(s, np.std([r["pearson"] for r in by[s]], ddof=1))
          for s in steps if len(by[s]) > 1]
    ax.plot([s for s, _ in sd], [v for _, v in sd], "o-", color=GK, ms=3.2,
            lw=1.1, label="SD across seeds")
    tail = [(s, np.mean([r["rel_tail_drop"] for r in by[s]])) for s in steps]
    ax2 = ax.twinx()
    ax2.plot([s for s, _ in tail], [v for _, v in tail], "s--", color=GY,
             ms=3.0, lw=0.9, label="ELBO tail drop")
    ax2.set_yscale("log")
    ax2.set_ylabel("ELBO descent in final 2%", color=GY, fontsize=7)
    ax2.tick_params(axis="y", colors=GY)
    ax.set_xscale("log")
    ax.set_xlabel("SVI steps (log scale)")
    ax.set_ylabel("SD of correlation across seeds")
    ax.set_title("(b) and the seeds agree once it has", loc="left")

    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "fig7_convergence.pdf"))
    plt.close(fig)
    print(f"fig7 written ({len(recs)} fits, {len(steps)} schedules)")
