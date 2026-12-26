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

---

# Amendments, 26 December 2026, after a first run and two independent reviews

These were made AFTER results had been seen, so they are corrections and not predictions. To avoid choosing
among them, every correction the corpus reviewer recommended was adopted together, before the rerun, whichever
way it moved the results. First-run headline values are kept here for comparison: Greek prose history rho .762
(within-register p .004); Koine .493; Classical .762; Hebrew criteria index .080; share index .355.

**Corpus.** Dionysius *On Thucydides* dropped (at least a quarter of it is Thucydides verbatim). Removed: `<q>` matter
in Eusebius (quoted documents, 39%); Epicurus' letters in Diogenes Laertius 10; ancient tables of contents in
Diodorus, Josephus *Antiquities*, Cassius Dio, Eusebius and Iamblichus; Polybius 34 and transliterated Latin; the
Strabo 7 epitome; Dio Chrysostom 37 and 64; bracketed endings in Mark and John; Lucian's *Peregrinus* (corrupt
file); the preface of Theophrastus' *Characters*; editors' sigla in Libanius; seven Appian files with no usable
text. `<q>` is kept elsewhere because it marks speeches the author composed: section 2 above was wrong to say that all marked quotations are removed.
Mark, Matthew and Luke are held out together, as are Porphyry and Iamblichus.

**Labels and dates changed from v5** (all of them; no date was chosen by its effect):
- herodotus: -440 +/- 20 -> -430 +/- 15
- isocrates: -375 +/- 20 -> -365 +/- 20
- aeschines: -345 +/- 15 -> -340 +/- 10
- hyperides: -340 +/- 15 -> -327 +/- 8
- aristotle_ethics: -335 +/- 10 -> -335 +/- 15
- aristotle_politics: -335 +/- 10 -> -335 +/- 15
- theophrastus_characters: -315 +/- 15 -> -319 +/- 15; genre prose_philosophy -> prose_other
- lxx_genesis: -270 +/- 20 -> -270 +/- 30
- lxx_exodus: -260 +/- 20 -> -260 +/- 30
- lxx_1kingdoms: -240 +/- 30 -> -200 +/- 50
- lxx_2maccabees: register LXX -> Koine
- polybius: -160 +/- 25 -> -145 +/- 15
- diodorus: -50 +/- 20 -> -45 +/- 15
- dionysius_antiquities: -20 +/- 15 -> -10 +/- 10
- strabo: -20 +/- 15 -> 18 +/- 8; register Atticizing -> Koine
- philo_opificio: 40 +/- 15 -> 30 +/- 15
- philo_moses: 40 +/- 15 -> 35 +/- 15
- josephus_war: 80 +/- 10 -> 78 +/- 5
- luke: 120 +/- 30 -> 90 +/- 25
- john: 100 +/- 20 -> 95 +/- 15
- apollodorus: -150 +/- 75 -> 100 +/- 75
- chariton: 100 +/- 40 -> 75 +/- 40
- plutarch_lives: 100 +/- 15 -> 105 +/- 12
- dio_chrysostom: 100 +/- 15 -> 95 +/- 15
- arrian_anabasis: 145 +/- 10 -> 140 +/- 15
- ignatius: 108 +/- 5 -> 120 +/- 30; genre prose_narrative -> letters
- appian: 155 +/- 15 -> 155 +/- 12
- pausanias: 160 +/- 15 -> 165 +/- 12
- lucian: 165 +/- 15 -> 170 +/- 15
- aristides_sacred: 170 +/- 15 -> 171 +/- 5
- galen: 180 +/- 15 -> 175 +/- 15
- clement: 200 +/- 15 -> 202 +/- 10
- aelian: register Koine -> Atticizing
- cassius_dio: 220 +/- 15 -> 218 +/- 12
- philostratus_sophists: 220 +/- 15 -> 238 +/- 8
- plotinus: 265 +/- 10 -> 262 +/- 8
- porphyry_pythagoras: 290 +/- 15 -> 285 +/- 20
- iamblichus: 305 +/- 15 -> 300 +/- 15; genre prose_philosophy -> prose_history
- eusebius: 315 +/- 15 -> 315 +/- 12
- libanius: 360 +/- 15 -> 375 +/- 20

**Features.** The optative pattern excluded -ειαν and -ειας (58% of its matches were nouns such as βασιλείαν). More
elided words are restored. The weqatal criterion counts only clauses that begin with the verb.

**Added analyses, unplanned:** a centered correlation (prediction minus training mean); date order within the
BCE and within the CE texts separately; other register labels for contested texts; dates redrawn from their sigmas;
each text left out in turn; the Greek index in every genre; prophecy and narrative indices on one scale, with
other assumptions about when change began; detection along the real narrative shift; blocked and split-half
controls for the source contrasts. The parallels are grouped by chapter of Chronicles; leaving out names in
-yah(u) was decided after seeing them.

# Analyses added for the rewritten article, 26 December 2026

Definitions fixed before running `run_paper.py`. These replace parts of v5 that had not been redone.
- **One ruler.** Distance between two groups' mean profiles, all features standardized on the same Hebrew passages. The
  part due to sampling is subtracted: d = sqrt(|difference|^2 - expected noise), the noise estimated from runs of neighbouring passages, not
  single ones. Intervals resample the runs. v5 subtracted a median shuffled distance, which is not on a linear scale.
- **Book pairs.** Prophetic books with 4 or more passages: are pairs on opposite sides of 586 further apart than pairs on the
  same side, and does distance grow with years between them? p-values permute dates among the books.
- **Dating error.** Planted change follows the true dates; the model is fitted and scored on wrong ones.
- **Calibration and intervals** for Greek, authors held out; interval widths taken from the other authors' errors.
- **Authorship in Greek.** After date, genre and register are regressed out, are works by one author more alike than others?
- **Isaiah 1-39.** Distance of each passage from the rest of its book, and nearest book, with neighbours left out.
- **Prose and poetry.** Prose particles (definite article, object marker, relative) per 1000 words by prophetic book: do they follow date, and what
  happens to P3 and P4 when they are regressed out?
- **Extra contrasts** for the book-pair table; Holm correction over all contrasts together.
