"""
Build each supporting-information item as its own PDF.

PLOS uploads supporting information one item per file, with the caption living
in the manuscript rather than in the file.  The combined supplement.pdf is kept
for the author's own reading and for the Zenodo deposit, but it is not what gets
uploaded; these six are.

Each item reuses the same .tex fragment the combined supplement inputs, so the
two cannot drift apart.  The wrapper carries no \maketitle and no page number,
because a supporting-information file is displayed on its own.
"""
import os
import subprocess

H = os.path.dirname(os.path.abspath(__file__))

PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{mathptmx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage[obeyspaces]{url}
\urlstyle{tt}
\usepackage{multirow}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{microtype}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\pagestyle{empty}
\begin{document}
"""

# output stem -> fragment to input
ITEMS = [
    ("S1_Table", "S1_table"),
    ("S2_Table", "S2_table"),
    ("S3_Text",  "S3_calibration"),
    ("S4_Table", "S4_criteria"),
    ("S5_Table", "S5_table"),
    ("S6_Table", "S6_table"),
]

OUT = os.path.join(H, "si_files")


def main():
    os.makedirs(OUT, exist_ok=True)
    for stem, frag in ITEMS:
        tex = os.path.join(OUT, stem + ".tex")
        with open(tex, "w") as f:
            # \input resolves against the supplement directory, so the
            # fragments stay in one place and are never copied.
            f.write(PREAMBLE + f"\\input{{../{frag}}}\n\\end{{document}}\n")
        r = subprocess.run(
            ["latexmk", "-pdf", "-interaction=nonstopmode", "-quiet",
             os.path.basename(tex)],
            cwd=OUT, capture_output=True, text=True)
        pdf = os.path.join(OUT, stem + ".pdf")
        ok = os.path.exists(pdf)
        n = ""
        if ok:
            info = subprocess.run(["pdfinfo", pdf], capture_output=True,
                                  text=True).stdout
            n = [l for l in info.splitlines() if l.startswith("Pages")][0]
        print(f"  {stem:<10} {'ok' if ok else 'FAILED':<7} {n}")
        if not ok:
            print(r.stdout[-1500:])
    subprocess.run("rm -f *.aux *.log *.fls *.fdb_latexmk *.out",
                   shell=True, cwd=OUT)


if __name__ == "__main__":
    main()
