"""
Build the S4 table: the 23 standard criteria, one row each.

The paper reported aggregates over "the 23 criteria" without ever listing them.
The list existed only as the CRITERIA dict in hurvitz_test.py, and the
operationalisations only in the extractor, so a referee could not check either
the membership of the list or the direction assignments -- and the direction
assignments carry argumentative weight, since "7 of 12 agree with the
literature" is a claim about someone else's predictions.

Provenance is deliberately uneven.  Where a criterion is securely attributable
to Polzin or Hurvitz it is cited; where the list was assembled from general
descriptions of Late Biblical Hebrew, the row says so rather than carrying an
invented citation.  An unsourced row is a weaker claim, not a hidden one.

Coverage is reported as the number of passages in which the feature is NON-ZERO,
which is the quantity hurvitz_test.py thresholds at 30 to decide usability.  It
is not the number in which the feature is defined; for a fraction over a rare
lexeme pair those are very different numbers, and the body text previously
conflated them.
"""
import os
import json
import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "supplement")
FEATS = "/home/claude/chunk_features_500_v2.csv"

# criterion key -> (display name, operationalisation, source tag)
#
# source tags:
#   P   Polzin 1976, the LBH prose typology
#   H   Hurvitz 1982/2014, the lexical-pair method
#   S   standard in descriptions of LBH, not attributed here to one source
INFO = {
    "frac_ani": ("\\emph{'\\u{a}n\\=i} / \\emph{'\\=an\\=ok\\^i}",
                 "count of \\emph{'\\u{a}n\\=i} over the two pronouns together", "P"),
    "rate_ani": ("\\emph{'\\u{a}n\\=i} rate",
                 "occurrences per 1000 words", "P"),
    "rate_anochi": ("\\emph{'\\=an\\=ok\\^i} rate",
                    "occurrences per 1000 words", "P"),
    "frac_she": ("relative \\emph{\\v{s}e-} / \\emph{'\\u{a}\\v{s}er}",
                 "\\emph{\\v{s}e-} over the two relatives together", "S"),
    "rate_asher": ("\\emph{'\\u{a}\\v{s}er} rate",
                   "occurrences per 1000 words", "S"),
    "rate_wayyiqtol": ("wayyiqtol rate",
                       "verbs tagged \\texttt{wayq} per 1000 words", "S"),
    "frac_wqtl_wayq": ("weqatal / wayyiqtol",
                       "weqatal clauses over waw-narrative clauses; "
                       "undefined below 5 such clauses", "S"),
    "rate_inf_abs": ("infinitive absolute rate",
                     "verbs tagged \\texttt{infa} per 1000 words", "P"),
    "rate_ut_nouns": ("\\emph{-\\^ut} abstract nouns",
                      "lexemes ending \\texttt{WT} per 1000 words", "H"),
    "frac_baqash": ("\\emph{biqq\\=e\\v{s}} / \\emph{\\v{s}\\=a'al}",
                    "\\emph{biqq\\=e\\v{s}} over the two verbs together", "H"),
    "frac_qahal": ("\\emph{q\\=ah\\=al} / \\emph{`\\=ed\\=ah}",
                   "\\emph{q\\=ah\\=al} over the two nouns together", "H"),
    "rate_const": ("construct-state nouns",
                   "nouns in the construct state per 1000 words", "P"),
    "rate_prs": ("pronominal suffixes",
                 "words carrying a pronominal suffix per 1000 words", "P"),
    "frac_cpen": ("casus pendens",
                  "fraction of clauses tagged as casus pendens", "S"),
    "rate_cpen_1k": ("casus pendens rate",
                     "casus pendens clauses per 1000 words", "S"),
    "frac_nmcl": ("nominal clauses",
                  "fraction of clauses that are nominal", "S"),
    "frac_niphal": ("niphal for qal passive",
                    "niphal verbs over all finite verbs", "S"),
    "frac_yld_nif": ("\\emph{y\\=alad} in niphal",
                     "niphal forms over all forms of the root", "S"),
    "frac_halak_piel": ("\\emph{h\\=alak} in piel",
                        "piel forms over all forms of the root", "S"),
    "frac_ysf_qal": ("\\emph{y\\=asap} in qal",
                     "qal forms over all forms of the root", "S"),
    "frac_zaqaq": ("\\emph{zqq}",
                   "never computed: the extractor returns undefined "
                   "unconditionally, the root having 7 attestations in the "
                   "whole Hebrew Bible", "S"),
    "rate_terem": ("\\emph{\\d{t}erem}",
                   "occurrences per 1000 words", "S"),
    "frac_anachnu": ("\\emph{'\\u{a}na\\d{h}n\\^u} / \\emph{na\\d{h}n\\^u}",
                     "\\emph{'\\u{a}na\\d{h}n\\^u} over the two forms together", "S"),
}

SRC = {"P": "Polzin 1976",
       "H": "Hurvitz 1982, 2014",
       "S": "standard, composite"}


def main():
    res = json.load(open(os.path.join(H, "results", "hurvitz_test.json")))
    pc = res["per_criterion"]
    P = pd.read_csv(FEATS)
    n_pass = len(P)

    rows = []
    for k, v in pc.items():
        name, op, src = INFO[k]
        col = P[k].astype(float)
        nz = int((col.fillna(0) != 0).sum())
        defined = int(col.notna().sum())
        if nz == 0:
            status = "empty"
        elif nz <= 30:
            status = f"rare ({nz})"
        else:
            status = f"usable ({nz})"
        rows.append(dict(key=k, name=name, op=op, src=src,
                         direction=v["direction"], nz=nz, defined=defined,
                         status=status, rho=v["rho_in_genre"]))
    # usable first, then rare, then empty; within each, by |rho|
    order = {"u": 0, "r": 1, "e": 2}
    rows.sort(key=lambda r: (order[r["status"][0]], -abs(r["rho"])))
    return rows, n_pass


def tex(rows, n_pass):
    L = [r"{\footnotesize",
         r"\setlength{\tabcolsep}{4pt}",
         r"\newcolumntype{C}[1]{>{\raggedright\arraybackslash}p{#1}}",
         r"\begin{longtable}{@{}C{0.15\linewidth}C{0.30\linewidth}c"
         r"C{0.17\linewidth}C{0.13\linewidth}r@{}}",
         r"\caption{\textbf{S4 Table. The 23 standard criteria.} "
         r"Each row gives the criterion as operationalized here, the "
         r"direction the literature predicts for Late Biblical Hebrew "
         r"($+$ increases with lateness, $-$ decreases, ? cited as "
         r"diagnostic without an agreed monotone direction), the source, "
         r"the coverage, and the Spearman correlation with date within the "
         r"prophecy genre at book level. "
         r"Coverage counts the passages, of "
         + str(n_pass) +
         r", in which the feature is non-zero, which is the quantity "
         r"thresholded at 30 to decide usability; a fraction over a rare "
         r"lexeme pair may be defined in many more passages than it is "
         r"non-zero in, and the two should not be confused. "
         r"Sources are given where a criterion is securely attributable; "
         r"rows marked \emph{standard, composite} were assembled from "
         r"general descriptions of Late Biblical Hebrew rather than from a "
         r"single identified proposal, and are correspondingly weaker "
         r"claims about what any individual scholar predicted. "
         r"The operationalizations are those of the feature extractor, not "
         r"of the cited works, and a scholar who operationalized the same "
         r"criterion differently could obtain a different number.}\\",
         r"\toprule",
         r"criterion & operationalization & dir. & source & coverage "
         r"& $\rho$ \\",
         r"\midrule", r"\endfirsthead", r"\toprule",
         r"criterion & operationalization & dir. & source & coverage "
         r"& $\rho$ \\",
         r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    for r in rows:
        d = {1: "$+$", -1: "$-$", 0: "?"}[r["direction"]]
        rho = ("--" if r["status"] == "empty"
               else f"{r['rho']:.2f}".replace("-", "$-$"))
        L.append(f"{r['name']} & {r['op']} & {d} & {SRC[r['src']]} & "
                 f"{r['status']} & {rho} \\\\")
    L.append(r"\end{longtable}")
    L.append(r"}")
    return "\n".join(L)


if __name__ == "__main__":
    rows, n_pass = main()
    open(os.path.join(OUT, "S4_criteria.tex"), "w").write(tex(rows, n_pass))
    keys = ["key", "name", "op", "src", "direction", "nz", "defined", "rho"]
    pd.DataFrame(rows)[keys].to_csv(
        os.path.join(OUT, "S4_criteria.csv"), index=False)
    print(f"{len(rows)} criteria -> S4_criteria.tex, S4_criteria.csv")
    from collections import Counter
    print("  status:", dict(Counter(r["status"].split()[0] for r in rows)))
    print("  source:", dict(Counter(r["src"] for r in rows)))
    print("\n  defined vs non-zero, where they differ:")
    for r in rows:
        if r["defined"] != r["nz"]:
            print(f"    {r['key']:<18} defined {r['defined']:>4}  "
                  f"non-zero {r['nz']:>4}")
