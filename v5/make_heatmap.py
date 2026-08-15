"""
Render the residual congruence matrix as a heat map, ordered by date.

Two things are being looked for and the ordering is chosen to show both.  Blocks
off the diagonal mean texts that share an unexplained signature -- the
same-author pairs, which the permutation test already found at phi +0.327 against
+0.022 for random pairs.  Banding ALONG the diagonal would mean something
different and more consequential: residual similarity decaying with date
distance, which is temporal structure the date term failed to absorb.  Sorting by
date puts that on the main diagonal where it can be seen rather than inferred.

Colour is a diverging scale because congruence has a meaningful zero: positive is
a shared signature, negative is an opposed one, and the midpoint has to read as
"nothing".  Each arm is monotone in lightness and the two arms are matched step
for step, so neither pole looks heavier than the other.  The two modes are not a
flip of one another: on the light surface the neutral midpoint is the lightest
step and both arms darken outward, while on the dark surface the midpoint recedes
to the surface and both arms lighten.  Those properties are asserted rather than
assumed -- building dark mode by reusing the light ramp put a pale step next to a
near-black midpoint, and the assert is what caught it.  The categorical CVD
validator does not apply to a diverging ramp and would fail it by design.
"""
import os
import json
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(H, "results")

# ---- OKLab, so the two arms can be lightness-matched -------------------
M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
               [0.2119034982, 0.6806995451, 0.1073969566],
               [0.0883024619, 0.2817188376, 0.6299787005]])
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
               [1.9779984951, -2.4285922050, 0.4505937099],
               [0.0259040371, 0.7827717662, -0.8086757660]])


def _srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c):
    return np.where(c <= 0.0031308, 12.92 * c,
                    1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)


def hex_to_oklab(h):
    rgb = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return M2 @ np.cbrt(M1 @ _srgb_to_lin(rgb))


def oklab_to_hex(lab):
    lms = np.linalg.solve(M2, np.asarray(lab, float)) ** 3
    rgb = np.clip(_lin_to_srgb(np.linalg.solve(M1, lms)), 0, 1)
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in rgb)


def lch(lab):
    L, a, b = lab
    return L, float(np.hypot(a, b)), float(np.arctan2(b, a))


def from_lch(L, C, h):
    return [L, C * np.cos(h), C * np.sin(h)]


BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
        "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
        "#0d366b"]
NEUTRAL = {"light": "#f0efec", "dark": "#383835"}
BLUE_HUE = lch(hex_to_oklab("#2a78d6"))[2]
RED_HUE = np.deg2rad(27.0)          # the palette's red family
ARM = 13
# Pole lightness per mode.  The two modes are not a flip of one another: on a
# light surface the neutral midpoint is the LIGHTEST step and both arms darken
# toward the poles, while on a dark surface the midpoint must recede toward the
# surface, so it is the darkest step and both arms lighten.  Building dark mode
# by reusing the light ramp puts a pale step next to a near-black midpoint, which
# is what the monotonicity assert caught.
POLE_L = {"light": 0.338, "dark": 0.780}
C_MAX = 0.125


def _arm(mode, hue):
    """ARM steps from just off the midpoint out to the pole, monotone in L."""
    mid_L = lch(hex_to_oklab(NEUTRAL[mode]))[0]
    out = []
    for k in range(1, ARM + 1):
        f = k / ARM
        L = mid_L + (POLE_L[mode] - mid_L) * f
        out.append(oklab_to_hex(from_lch(L, C_MAX * f ** 0.8, hue)))
    return out


def ramp(mode):
    """Diverging ramp, 13 steps per arm, lightness-matched across the middle."""
    neg = _arm(mode, BLUE_HUE)[::-1]          # pole -> midpoint
    pos = _arm(mode, RED_HUE)                 # midpoint -> pole
    stops = neg + [oklab_to_hex(hex_to_oklab(NEUTRAL[mode]))] + pos
    # A diverging ramp is not monotone end to end -- it peaks at the neutral
    # midpoint and darkens toward both poles.  What has to hold is that each arm
    # is monotone, that the midpoint is the lightest step, and that the two arms
    # are matched step for step, so neither pole reads as heavier than the other.
    L = [lch(hex_to_oklab(s))[0] for s in stops]
    k = len(neg)
    up = mode == "dark"            # dark: midpoint darkest, arms lighten
    lo, hi = (L[:k + 1], L[k:]) if not up else (L[:k + 1][::-1], L[k:][::-1])
    assert all(a <= b + 1e-6 for a, b in zip(lo, lo[1:])), \
        f"negative arm is not monotone in lightness ({mode})"
    assert all(a >= b - 1e-6 for a, b in zip(hi, hi[1:])), \
        f"positive arm is not monotone in lightness ({mode})"
    extreme = min(L) if up else max(L)
    assert abs(L[k] - extreme) < 1e-6, \
        f"the neutral midpoint is not the extreme step ({mode})"
    worst = max(abs(L[k - 1 - i] - L[k + 1 + i]) for i in range(len(neg)))
    assert worst < 0.02, f"arms differ in lightness by {worst:.3f} ({mode})"
    return stops


def colour(v, vmax, stops):
    t = np.clip((v / vmax + 1) / 2, 0, 1) * (len(stops) - 1)
    return stops[int(round(t))]


CELL = 12
PAD_L, PAD_T, PAD_R, PAD_B = 66, 66, 26, 40


def build():
    S = np.load(os.path.join(RES, "resid_tucker.npy"))
    meta = json.load(open(os.path.join(RES, "residual_structure.json")))
    texts, authors = meta["texts"], meta["authors"]
    man = {t["id"]: t for t in
           json.load(open(os.path.join(H, "data", "greek_manifest.json")))}
    dates = np.array([man[t]["date_ce"] for t in texts], float)

    o = np.argsort(dates)
    S, texts = S[np.ix_(o, o)], [texts[i] for i in o]
    authors, dates = [authors[i] for i in o], dates[o]
    n = len(texts)
    vmax = float(np.abs(S[~np.eye(n, dtype=bool)]).max())

    W = PAD_L + n * CELL + PAD_R
    Ht = PAD_T + n * CELL + PAD_B

    def grid():
        """Cells carry a step CLASS, not a hex fill.

        The first version baked light-mode hexes into the rects and only swapped
        the legend, so dark mode rendered a light-mode matrix on a dark card.
        Emitting the step index as a class and defining the 27 steps twice in CSS
        lets the whole matrix swap with the mode, and halves the file.
        """
        stops = ramp("light")
        out = []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                k = int(round(np.clip((S[i, j] / vmax + 1) / 2, 0, 1)
                               * (len(stops) - 1)))
                out.append(
                    f'<rect x="{PAD_L+j*CELL}" y="{PAD_T+i*CELL}" '
                    f'width="{CELL}" height="{CELL}" class="s{k}" '
                    f'data-i="{i}" data-j="{j}"/>')
        for i in range(n):
            out.append(f'<rect x="{PAD_L+i*CELL}" y="{PAD_T+i*CELL}" '
                       f'width="{CELL}" height="{CELL}" class="dg"/>')
        # same-author pairs get a ring, so identity is not colour-alone
        for i in range(n):
            for j in range(n):
                if i < j and authors[i] == authors[j]:
                    for (a, b) in ((i, j), (j, i)):
                        out.append(
                            f'<rect x="{PAD_L+b*CELL+1}" y="{PAD_T+a*CELL+1}" '
                            f'width="{CELL-2}" height="{CELL-2}" fill="none" '
                            f'stroke="var(--ink)" stroke-width="1.5" '
                            f'pointer-events="none"/>')
        return "\n".join(out)

    step_css = "\n".join(
        f".s{k}{{fill:{c}}}" for k, c in enumerate(ramp("light")))
    step_css_dark = "\n".join(
        f".s{k}{{fill:{c}}}" for k, c in enumerate(ramp("dark")))

    # Ticks mark where a date falls in the ordering, so they are unevenly
    # spaced -- the corpus is dense between 400 and 300 BCE and thin after.
    # Labels that would collide are dropped rather than drawn on top of one
    # another; the first render put "300 BCE200 BCE" on the axis.
    ticks, placed = [], []
    for target in (-400, -300, -200, -100, 0, 100, 200, 300):
        k = int(np.argmin(np.abs(dates - target)))
        x = PAD_L + k * CELL + CELL / 2
        if any(abs(x - q) < 46 for q in placed):
            continue
        placed.append(x)
        lab = f"{abs(target)} {'BCE' if target < 0 else 'CE'}" if target else "0"
        ticks.append(f'<text x="{x}" y="{PAD_T-8}" class="tick" '
                     f'text-anchor="middle">{lab}</text>')
        ticks.append(f'<text x="{PAD_L-8}" y="{PAD_T+k*CELL+CELL/2+3}" '
                     f'class="tick" text-anchor="end">{lab}</text>')

    legend = []
    for mode in ("light", "dark"):
        stops = ramp(mode)
        cells = "".join(
            f'<rect x="{k*14}" y="0" width="14" height="12" fill="{c}"/>'
            for k, c in enumerate(stops))
        legend.append(f'<g class="lg lg-{mode}">{cells}</g>')

    rows = "".join(
        f"<tr><td>{texts[i]}</td><td>{authors[i]}</td>"
        f"<td class='n'>{dates[i]:.0f}</td></tr>" for i in range(n))

    pairs = sorted((S[i, j], texts[i], texts[j], authors[i])
                   for i in range(n) for j in range(n)
                   if i < j and authors[i] == authors[j])[::-1]
    prow = "".join(f"<tr><td>{a}</td><td>{t1}</td><td>{t2}</td>"
                   f"<td class='n'>{v:+.3f}</td></tr>"
                   for v, t1, t2, a in pairs)

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Residual congruence between Greek texts</title>
<style>
.viz-root {{
  color-scheme: light;
  --surface-1:#fcfcfb; --plane:#f9f9f7; --ink:#0b0b0b; --ink-2:#52514e;
  --muted:#898781; --grid:#e1e0d9; --border:rgba(11,11,11,0.10);
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) .viz-root {{
    color-scheme: dark;
    --surface-1:#1a1a19; --plane:#0d0d0d; --ink:#ffffff; --ink-2:#c3c2b7;
    --muted:#898781; --grid:#2c2c2a; --border:rgba(255,255,255,0.10);
  }}
  :root:where(:not([data-theme="light"])) .lg-light {{ display:none; }}
  :root:where(:not([data-theme="light"])) .lg-dark  {{ display:inline; }}
}}
.lg-dark {{ display:none; }}
{step_css}
.dg {{ fill:var(--grid); }}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) {{ {step_css_dark} }}
}}
body {{ margin:0; background:var(--plane); font:14px/1.5 system-ui,
  -apple-system,"Segoe UI",sans-serif; color:var(--ink); }}
.viz-root {{ background:var(--plane); padding:28px 24px 40px; }}
.card {{ background:var(--surface-1); border:1px solid var(--border);
  border-radius:10px; padding:20px 22px; max-width:980px; margin:0 auto; }}
h1 {{ font-size:18px; margin:0 0 4px; font-weight:600; }}
p.sub {{ margin:0 0 18px; color:var(--ink-2); font-size:13px; max-width:70ch; }}
.tick {{ fill:var(--muted); font-size:10px; }}
svg {{ display:block; max-width:100%; height:auto; }}
.legend {{ display:flex; align-items:center; gap:10px; margin:14px 0 4px;
  font-size:12px; color:var(--ink-2); }}
#tip {{ position:fixed; pointer-events:none; opacity:0; transition:opacity .1s;
  background:var(--surface-1); color:var(--ink); border:1px solid var(--border);
  border-radius:8px; padding:8px 10px; font-size:12px; max-width:320px;
  box-shadow:0 4px 16px rgba(0,0,0,.16); z-index:9; }}
#tip b {{ font-weight:600; }}
table {{ border-collapse:collapse; font-size:12px; width:100%; margin-top:8px; }}
th,td {{ text-align:left; padding:3px 8px;
  border-bottom:1px solid var(--grid); }}
td.n {{ text-align:right; font-variant-numeric:tabular-nums; }}
details {{ margin-top:18px; }} summary {{ cursor:pointer; color:var(--ink-2);
  font-size:13px; }}
.note {{ font-size:12px; color:var(--muted); margin-top:10px; }}
</style></head>
<body><div class="viz-root"><div class="card">
<h1>What the model cannot explain, text by text</h1>
<p class="sub">Tucker congruence between residual feature profiles &mdash; what is
left of each Greek text after the baseline, its genre, its register and its date
are accounted for. Both axes are the 63 texts in date order. Outlined cells are
pairs by the same author. Hover any cell for the pair.</p>
<svg viewBox="0 0 {W} {Ht}" role="img"
     aria-label="63 by 63 matrix of residual congruence between Greek texts,
     ordered by date">
{"".join(ticks)}
<g id="cells">{grid()}</g>
</svg>
<div class="legend">
  <span>opposed &minus;{vmax:.2f}</span>
  <svg width="{27*14}" height="12" viewBox="0 0 {27*14} 12">{"".join(legend)}</svg>
  <span>shared +{vmax:.2f}</span>
</div>
<p class="note">Same-author pairs average &phi; +0.327 against +0.022 for
random pairs (p &lt; 0.0002, 5,000 permutations). Genre and register leave
nothing behind: p = 0.20 and p = 0.76.</p>
<details><summary>Same-author pairs, as a table</summary>
<table><thead><tr><th>author</th><th>text</th><th>text</th>
<th class="n">&phi;</th></tr></thead><tbody>{prow}</tbody></table></details>
<details><summary>Texts, in the order plotted</summary>
<table><thead><tr><th>text</th><th>author</th><th class="n">date</th></tr>
</thead><tbody>{rows}</tbody></table></details>
</div></div>
<div id="tip"></div>
<script>
const T = {json.dumps(texts)}, A = {json.dumps(authors)},
      D = {json.dumps([float(x) for x in dates])},
      V = {json.dumps([[round(float(x), 4) for x in r] for r in S])};
const tip = document.getElementById('tip');
const fmt = d => (d < 0 ? Math.abs(d) + ' BCE' : d + ' CE');
document.getElementById('cells').addEventListener('mousemove', e => {{
  const r = e.target.closest('rect');
  if (!r || !r.dataset.i) {{ tip.style.opacity = 0; return; }}
  const i = +r.dataset.i, j = +r.dataset.j;
  tip.innerHTML = '<b>' + T[i] + '</b><br>' + A[i] + ', ' + fmt(D[i]) +
    '<hr style="border:none;border-top:1px solid var(--grid);margin:6px 0">' +
    '<b>' + T[j] + '</b><br>' + A[j] + ', ' + fmt(D[j]) +
    '<br><br>congruence <b>' + V[i][j].toFixed(3) + '</b>';
  tip.style.opacity = 1;
  tip.style.left = Math.min(e.clientX + 14, innerWidth - 340) + 'px';
  tip.style.top = Math.min(e.clientY + 14, innerHeight - 150) + 'px';
}});
document.getElementById('cells').addEventListener('mouseleave',
  () => tip.style.opacity = 0);
</script></body></html>"""


if __name__ == "__main__":
    html = build()
    p = os.path.join(RES, "residual_congruence.html")
    open(p, "w").write(html)
    print(f"wrote {p}  ({len(html)/1024:.0f} KB)")
