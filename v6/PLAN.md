# Analysis plan, version 6

Written 26 December 2026, before the rebuilt Greek corpus was assembled or any result computed on it.
Version 5 (the analysis submitted to PLOS ONE and withdrawn) is superseded: see `CHANGES.md`.

## What was already known when this was written
This is a correction, not a blind study. The December audit had already shown, on the old data or on partly
corrected data: Greek prose history r about .59 to .65; prose philosophy collapsing after correction; Hebrew
prophecy not distinguishable from zero by any of about 30 tests; the 12-criteria index at rho about +.19 to
+.24 (n.s.); the share index at +.35 (one-sided p .08); the Chronicles // Samuel-Kings test in the predicted
direction. Nothing below that repeats one of these counts as a fresh confirmation.

## 1. Greek corpus
1. Every text is selected by explicit CTS identifier in `corpus/greek_corpus.json`, from pinned commits of
   PerseusDL/canonical-greekLit (7d430e7) and OpenGreekAndLatin/First1KGreek (7d1ceb0).
2. Every text must pass an identity check: the catalogue title, plus signature words that the named work must
   contain (and, for texts wrong in v5, words it must not).
3. Where the named work is not in either repository, the same author's nearest work is substituted if its
   authorship and date are as secure; otherwise the entry is dropped.
   - *Life of Plotinus* is not available: Porphyry's *Life of Pythagoras* replaces it.
   - *Life of Aesop*: the only available text is the Planudean recension. DROPPED.
   - *Testament of Abraham* (recension A): no external date for the recension. DROPPED.
4. Collected orators: speeches widely regarded as spurious are left out (lists in the corpus file).
5. Label corrections: Aelian is Atticizing (v5: Koine). Pseudo-Apollodorus is dated 100 CE +/- 75
   (v5: 150 BCE), following the common 1st-2nd c. CE dating. Ignatius' letters are genre "letters".
   "ancient_Attic" is renamed "Classical", because Herodotus writes Ionic.
6. Each date carries a grade: A (author's life or events fix it) or B (scholarly estimate). Grade-A-only is a
   sensitivity analysis.

## 2. Text cleaning (new code)
- Only the edited text: notes, apparatus, headers, bibliography, numerals and marked quotations are removed,
  but the running text FOLLOWING a removed element is kept (v5 deleted it).
- No sentence is deleted for containing a particular word (v5 deleted sentences with λέγει, ἔφη, ποιεῖ and,
  in 17 texts, κατά, ὅτι and ὡς).
- Words broken across lines are rejoined. Accents, breathings and case are removed; lunate and final sigma
  become σ. Elided and assimilated common words are restored (δ’ = δε, ἐφ’ = επι, etc.), so that an editor's
  apostrophe is not a feature.
- Passages of about 500 words at sentence ends, as before. Token count is not a feature (it was in v5).

## 3. Hebrew data
- One feature table for everything: the released 576-column prophecy table (`big_features_500`: lexeme rates,
  parts of speech, morphology, phrase features). The unreleased 587-column table is not used.
- Extraction no longer depends on the language of the installed book names.
- `-ut` nouns are counted from an explicit list, excluding *death, sister, sign, covenant* and other words
  whose final -ut or -t belongs to the root or an ordinary feminine ending.

## 4. Statistics
- Estimator: ridge regression on text means, penalty chosen inside each training fold (grid 10^-2 to 10^6).
- Correlation: Spearman with averaged ties is primary; Pearson reported beside it, and labelled.
- Baseline: the mean date of the TRAINING texts.
- p-values: (b+1)/(m+1), penalty re-chosen in every permutation. The permutation median is always printed,
  because leave-one-out correlations are negative under the null.
- Greek texts are held out by AUTHOR (primary); by text is reported for comparison.
- Leading axis: standardization uses no dates; its leakage was measured in the audit and is negligible.

## 5. Primary analyses
| | Question | Test |
|---|---|---|
| P1 | Does the method work inside one Greek genre? | prose history, held out by author, dates permuted within genre |
| P2 | Does it work inside one Greek register, where register cannot help? | Koine; Classical; Atticizing separately |
| P3 | Hebrew prophecy, learned direction | ridge, 17 books |
| P4 | Hebrew prophecy, direction supplied by the literature | index of the paper's 12 usable signed criteria; and the 14-variant share index fixed by the council's advocate |
| P5 | Would each method have seen a Greek-sized change? | planted changes: random; along the index; at cosine .8, .5, .3 |
| P6 | Does the share index work in Hebrew where relative order is known? | Chronicles against its Samuel-Kings parallels, by pericope, with and without the spelling of David; placebo parallels |

The Greek counterpart of P4 is a nine-item index fixed here from standard handbook differences between Classical
and later Greek (signs in brackets; from general knowledge, not looked up): optative (-), -ττ- against -σσ- (-),
particles δή γε τοι μήν που (-), μέν (-), infinitives (-), ἵνα against ὅπως (+), εἰς against ἐν (+),
καί against δέ (+), θέλω against ἐθέλω (+). Tested on prose history and on non-Atticizing prose history.

## 6. Secondary
Register-mean rule; grade-A dates only; date-anchor tiers in Hebrew; conservative core chapters (Isaiah 1-39
without 13-14, 24-27, 34-39; Micah 1-3; Jeremiah without 30-31 and 46-51); archaizing displacement;
estimator comparison; source contrasts with split-half and blocked controls; Isaiah 36-39; register transfer.

## 7. What will be reported
- Required corpus size only as a range over curve shapes and resampled books, never as a single number.
- No amplitude is "observed" unless its interval excludes zero.
- Every analysis run is in `results/`, including those that fail.

## 8. Reading the outcome
- If P1 and P2 fail, there is no positive control for the ridge method and the paper cannot use one.
- If P3 is null and P5 shows low detection, P3 is uninformative about Hebrew, and is said to be.
- If P4 is null and P5 shows high detection for change along the criteria, that is evidence against change of
  that kind and size within prophecy, limited to change aligned with the criteria.
