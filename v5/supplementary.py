"""
Build the two supporting-information tables: the corpus manifests.

A referee cannot check a dating study without seeing which texts were used and
what fixes each date, and neither manifest is small enough to sit in the body.
So both go to supporting information, as CSV for the deposit and as LaTeX for
the supplement PDF.

The Hebrew table carries the anchor tier from anchor_tiers.py and the rationale
string that justifies it, because the sensitivity analysis of s4.2 is only
interpretable if the reader can see which books fall in which tier and why.
"""
import os
import csv
import json

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "supplement")
os.makedirs(OUT, exist_ok=True)

TIER_NAME = {"1a": "in-book dated setting",
             "1b": "superscription",
             "2": "presupposed event",
             "3": "literary judgment"}


def esc(s):
    """LaTeX-safe, for manifest strings written as prose."""
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("_", r"\_"), ("#", r"\#"), ("$", r"\$"),
                 ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    return s


def greek_rows():
    man = json.load(open(os.path.join(H, "data", "greek_manifest.json")))
    it = man.items() if isinstance(man, dict) else [(x["id"], x) for x in man]
    import pandas as pd
    D = pd.read_csv(os.path.join(H, "data", "greek_chunks_500.csv"))
    # Passages are keyed by "unit", which is the manifest id with a chunk
    # suffix; the bare first column is a running chunk index and counting it
    # gives every text one passage.
    n_pass = (D["unit"].str.replace(r"_c\d+$", "", regex=True)
              .value_counts().to_dict())
    rows = []
    for _, v in it:
        rows.append(dict(
            id=v["id"], author=v.get("author", ""), work=v.get("work", ""),
            date_ce=v["date_ce"], sigma=v["date_sigma"],
            genre=v["genre"], register=v["register"],
            passages=int(n_pass.get(v["id"], 0)),
            archaizing="yes" if v["register"] == "Atticizing" else "no",
            source=v.get("tlg_ref", "")))
    rows.sort(key=lambda r: (r["genre"], r["date_ce"]))
    return rows


def hebrew_rows():
    man = json.load(open("/home/claude/gt/hebrew/corpus_manifest_v2.json"))
    tiers = json.load(os.path.join(H, "results", "anchor_tiers.json")
                      and open(os.path.join(H, "results",
                                            "anchor_tiers.json")))
    tier_of, why = tiers["tiers"], tiers["rationale"]
    rows = []
    for grp in ("training", "holdouts"):
        for v in man[grp]:
            i = v["id"]
            rows.append(dict(
                id=i, date_bce=v["date_bce"], sigma=v["date_sigma"],
                genre=v.get("genre", ""), register=v.get("register", ""),
                tier=tier_of.get(i, ""),
                tier_name=TIER_NAME.get(tier_of.get(i, ""), ""),
                role="held out" if grp == "holdouts" else "training",
                anchor=why.get(i, v.get("anchor", ""))))
    rows.sort(key=lambda r: (r["tier"] or "z", -r["date_bce"]))
    return rows


def write_csv(rows, name):
    p = os.path.join(OUT, name)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return p


def greek_tex(rows):
    # Fixed column widths, not l/l.  Some of these work titles run to fifty
    # characters ("Bibliotheca Historica (Books 1-5, 11-20)"), and an l column
    # sets them on one line however far past the margin that goes; the first
    # build pushed the last two columns off the page.
    L = [r"{\footnotesize",
         r"\setlength{\tabcolsep}{4pt}",
         r"\newcolumntype{R}[1]{>{\raggedright\arraybackslash}p{#1}}",
         r"\begin{longtable}{@{}R{0.17\linewidth}R{0.29\linewidth}"
         r"rrR{0.09\linewidth}R{0.10\linewidth}r@{}}",
         r"\caption{\textbf{S1 Table. The Greek corpus.} 63 prose texts. "
         r"Dates are given with an explicit era. The $\sigma$ column is the per-text "
         r"standard deviation used as the prior width. Passages are 500-word "
         r"units. "
         r"Register \emph{Atticizing} marks the Second Sophistic imitators "
         r"used as the archaizing control.}\\",
         r"\toprule",
         r"author & work & date & $\sigma$ & genre & register & passages \\",
         r"\midrule", r"\endfirsthead", r"\toprule",
         r"author & work & date & $\sigma$ & genre & register & passages \\",
         r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    for r in rows:
        # era spelled out rather than signed, for the reason given in the caption
        yr = (f"{-r['date_ce']} BCE" if r['date_ce'] < 0 else f"{r['date_ce']} CE")
        L.append(f"{esc(r['author'])} & {esc(r['work'])} & {yr} & "
                 f"{r['sigma']} & {esc(r['genre'].replace('prose_',''))} & "
                 f"{esc(r['register'].replace('ancient_Attic', 'anc. Attic'))}"
                 f" & {r['passages']} \\\\")
    L.append(r"\end{longtable}")
    L.append(r"}")
    return "\n".join(L)


def hebrew_tex(rows):
    L = [r"{\footnotesize",
         r"\setlength{\tabcolsep}{4pt}",
         r"\newcolumntype{Q}[1]{>{\raggedright\arraybackslash}p{#1}}",
         r"\begin{longtable}{@{}Q{0.15\linewidth}lrr"
         r"Q{0.09\linewidth}Q{0.40\linewidth}@{}}",
         r"\caption{\textbf{S2 Table. The Hebrew corpus and its date "
         r"anchors.} 25 books from the ETCBC/BHSA text. Dates are BCE "
         r"throughout. "
         r"Tier records how the date is fixed, and is the variable of the "
         r"sensitivity analysis in \S4.2: 1a an in-book dated setting, "
         r"1b a superscription naming datable figures, 2 a presupposed "
         r"event, 3 literary judgment.}\\",
         r"\toprule",
         r"book & tier & date & $\sigma$ & genre & what fixes the date \\",
         r"\midrule", r"\endfirsthead", r"\toprule",
         r"book & tier & date & $\sigma$ & genre & what fixes the date \\",
         r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    for r in rows:
        L.append(f"{esc(r['id'])} & {r['tier'] or '--'} & {r['date_bce']} BCE & "
                 f"{r['sigma']} & {esc(r['genre'])} & {esc(r['anchor'])} \\\\")
    L.append(r"\end{longtable}")
    L.append(r"}")
    return "\n".join(L)


if __name__ == "__main__":
    g, h = greek_rows(), hebrew_rows()
    print(f"Greek  {len(g)} texts, {sum(r['passages'] for r in g)} passages")
    print(f"Hebrew {len(h)} books")
    print(" ", write_csv(g, "S1_greek_manifest.csv"))
    print(" ", write_csv(h, "S2_hebrew_manifest.csv"))
    open(os.path.join(OUT, "S1_table.tex"), "w").write(greek_tex(g))
    open(os.path.join(OUT, "S2_table.tex"), "w").write(hebrew_tex(h))
    print("  wrote S1_table.tex, S2_table.tex")
    from collections import Counter
    print("\n  tier counts:", dict(Counter(r["tier"] or "unassigned"
                                           for r in h)))
