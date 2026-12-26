# Plan: the archaizing tests redone

Written 26 December 2026, before running anything below on the version 6 corpus. Already known when this was written:
the version 5 results (best AUC .650, three of four statistics below .5; strictest imitators 203 years early), the
version 6 displacement (89 years, interval -23 to 221), and the group sizes. Nothing else.

## The question
Scholars who date archaic-looking Hebrew poems early argue that a late imitator would give himself away by uneven or
mixed usage, and that density and consistency therefore show real age. Greek has imitators whose dates are known. Do they
give themselves away, and to what kind of test?

## Groups
- **Genuinely old:** the 17 Classical texts (13 authors). This is the comparison the argument needs. Version 5 compared
  the imitators with every other text, late Koine included.
- **Imitators:** the 13 Atticizing texts (12 authors).
- **Late, not imitating:** Koine texts, used in T3 and as a secondary comparison in T1.

The unit is the author. Authors with two texts count once (their texts are averaged). p-values permute authors between groups, are
two-sided (an AUC well below .5 is a signal too, which version 5 ignored), and use 9,999 permutations (999 for T4).

## Tests
**T1. The four version 5 statistics**, same definitions: channel gap, incoherence, dispersion, misfit. Each text is scored by
a date model trained on non-imitating texts by other authors. Repeated with every text cut to 13 passages, since some
of these depend on length.

**T2. The consistency criterion itself.** Seven spelling or word choices where Attic and later Greek differ:
ττ/σσ (in alternating stems only), γίγνομαι/γίνομαι, γιγνώσκω/γινώσκω, ξύν/σύν, ἐς/εἰς, ἐθέλω/θέλω, εὐθύς/εὐθέως.
For each text and pair with at least 10 tokens, s = share of the older or Attic-marked form.
  - *Mixture*: mean of 4s(1-s). The criterion predicts imitators are MORE mixed than the genuinely old.
  - *Density*: mean of s. The criterion predicts imitators use FEWER old forms.
T1 and T2 make six tests against the genuinely old, corrected together (Holm).

**T3. The usual procedure: compare with an early corpus and a late one.** A ridge classifier learns Classical against Koine,
with no imitator in training. Position 0 = average Koine, 1 = average Classical, held out by author. Where do imitators
fall, and how many land on the old side of the midpoint?

**T4. The best case for detection: known imitators to learn from.** A ridge classifier learns Classical against Atticizing.
Every pair of one old author and one imitator is held out in turn and scored (an unbiased AUC). Repeated with the grammar
features alone; for same-genre pairs only; without Herodotus (Ionic, not Attic).

**T5. Length.** T2, T3 and T4 on single stretches of about 228 words, the length of the Song of the Sea (up to 40 per text).

**T6. Displacement and strictness.** The version 5 strictness codes are kept unchanged for texts still in the group; Aelian
was never coded and is left out. The codes were assigned after seeing the version 5 displacements, so this stays exploratory.

## How each outcome will be read
- T1 and T2 near .5: unevenness does not expose these imitators. State the interval, because 12 against 13 authors is a small test.
- T1 or T2 well above .5 in the predicted direction: the consistency criterion works, and the Biblica and VT drafts are wrong on this.
- T4 high: imitators CAN be told from the old when labelled examples exist, so "known imitators cannot be identified from
  their language" is false as a general statement, whatever T1 and T2 show. The claim would have to be limited to
  the criterion of consistency.

## Limits known in advance
The seven pairs come from general knowledge of Atticism. Copyists and modern editors have regularized exactly
these spellings. Greek prose in the original says nothing directly about Hebrew verse.

## Amendments, made after the first run
- The word lists for two pairs let in false matches (Αἰγινήτης under γίνομαι; Συρακούσιοι, Σύλλας, Συρία and ξύλον under
  σύν/ξύν). Corrected and rerun. First run: mixture AUC .833, p .0032; density .526, p .85.
- Robustness checks on the mixture result were added (dropping each pair, each author, Herodotus).

### After an independent review (26 December 2026)
The reviewer reproduced the run and recomputed the main result with separate code and word lists (.84). Changes that followed:
- **Density was misread.** It is now reported separately for forms Koine lost and forms already rare in Attic, which go
  in opposite directions. The plan's reading ("near .5: density does not expose imitators") does not hold.
- εἷς "one" was being counted as the preposition εἰς, because accents are stripped. Corrected for whole works
  (`corpus/heis.csv`); the 228-word stretches still include it. No main figure changed.
- Arrian's *Epictetus* (Koine) had been labelled an imitator in one comparison (imitators against later Koine). Corrected.
- Added: `edition_check.py`; results by number of usable forms; strictness by author; calibrated incoherence.
- Known and left alone: the source file used for Plutarch's *Moralia* is Bernardakis (1889), which is more mixed than Babbitt's Loeb.
