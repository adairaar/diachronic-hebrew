# Superseded: use `../v6`

**The Greek corpus analysed here contains at least 16 mislabelled texts, and several headline numbers below do not
hold.** See `../v6/CHANGES.md`. Kept as a record.

---

# What can linguistic dating detect? (version 5)

Analysis code and result files for *"What can linguistic dating detect? A
control-corpus validation, with an application to Biblical Hebrew"* (Aaron
Adair).

The manuscript itself is not in this repository. The archival deposit, which
contains the code, the results, and the redistributable data together, is at
[doi:10.5281/zenodo.21935201](https://doi.org/10.5281/zenodo.21935201) (concept
DOI; always resolves to the current version).

## What the study does

Texts are routinely dated by their language. For Biblical Hebrew this reasoning
supports an extensive literature, and the debate over whether it works has run
for four decades without anyone stating how large a chronological signal would
have to be before the surviving evidence could reveal one. This study measures
that quantity.

The design turns on a **control corpus**. Every procedure applied to Hebrew is
first applied unchanged to 63 ancient Greek prose texts whose dates are fixed
externally — by biography, synchronism, and historical record rather than by
literary judgment. Greek supplies what Hebrew cannot: a case where a real
diachronic signal exists and its size can be measured. Without such a case a
null result in Hebrew is uninterpretable, being equally consistent with no
signal and with a large signal the corpus cannot resolve.

Headline results:

- **Greek**: chronology is recoverable inside a single genre (Spearman
  ρ = 0.59); the real effect measures about 0.70 standardized units per century;
  0 of 500 within-genre anchor permutations reach the observed fit.
- **Greek, the qualification**: placing every text at its register's central
  date, using no language at all, beats the fitted model (MAE 77 vs 155 years).
  Group assignment does most of the apparent work.
- **Hebrew**: no within-genre chronological signal at any level of anchor
  security, while the same features recover source-critical divisions at
  0.87–0.94 accuracy — so the null concerns the chronological signal, not the
  instrument.
- **The bound**: the detectability floor and fitted power curve put the corpus
  needed for 80% detection at roughly 79 anchored books (95% CI 55–136),
  against the 18 that exist.

## Layout

| Path | Contents |
|---|---|
| `*.py` | Analysis scripts, one per question; each writes a named file into `results/` |
| `linear_comparison/` | The penalized estimator of §2.3 and the matched-protocol comparisons |
| `results/` | Every result file the paper cites, as JSON |
| `data/greek_manifest.json` | The Greek corpus manifest: dates, priors, genre, register |
| `supplement/*.csv` | Corpus manifests as published in S1 and S2 |
| `figures.py` | Builds all five figures |
| `audit_numbers.py` | Cross-checks every number in the manuscript against `results/` |

Some scripts (`hbayes_*.py`, `null_hbayes.py`, `convergence.py`) belong to a
hierarchical Bayesian estimator that was **removed from the paper** because its
latent factors would not converge to a stable answer across step budgets. They
are kept here as a record of work done rather than as part of the analysis; no
number in the manuscript depends on them.

## Reproducing

The two corpora are handled differently, and the difference is a licensing one
rather than a methodological one.

**Greek.** The passage table (`data/greek_chunks_500.csv`, 62 MB) is derived from
the Perseus Digital Library and the First Thousand Years of Greek project, both
CC BY-SA 4.0, and is redistributed under the same license in the Zenodo deposit.
It is excluded here only for its size.

**Hebrew.** The feature table is **not** distributed, here or in the deposit. It
derives from the annotation layer of the ETCBC/BHSA dataset
([doi:10.17026/dans-z6y-skyh](https://doi.org/10.17026/dans-z6y-skyh)), released
under CC BY-NC 4.0; the non-commercial clause travels with any derivative, and
commercial use requires the consent of the German Bible Society. `hebrew_reextract.py`
regenerates the table exactly from a copy of BHSA obtained directly from the
ETCBC, pinned to the 2021 version. `validate_extraction.py` then re-derives the
counts independently and checks them against Strong's concordance and the
published corpus totals.

## Verification

`audit_numbers.py` walks the manuscript, extracts every numeral, and matches it
against the stored result files. `validate_extraction.py` opens BHSA
independently, shares no code with the extraction pipeline, and recounts: corpus
totals match the published figures exactly at 426,590 words and 88,131 clauses,
and the two pronouns of Polzin's first criterion count 874 and 359 occurrences
against 874 and 359 in Strong's — figures nobody in this project produced.

## License

Code is MIT, under the repository-root `LICENSE`. Derived data files carry the license of the corpus
they come from: the Greek material is CC BY-SA 4.0, and the Hebrew feature table
is CC BY-NC 4.0 and is therefore not included. The corpus manifests under
`supplement/` are original to this work and are CC BY 4.0.
