# Results, version 6

Generated from `results/*.json`. Rho is Spearman's. Baseline: always guessing the mean training date. Leave-one-out correlations are negative by chance, so read rho against the chance column.

## 1. Greek: the method works inside a genre

Authors held out.

| | n | error / baseline (years) | rho | rho expected by chance | p | centered rho |
|---|---|---|---|---|---|---|
| all texts | 60 | 149 / 221 | +0.58 | -0.16 | 0.0005 | +0.60 |
| **prose history** | 25 | 109 / 201 | +0.83 | -0.79 | 0.0005 | +0.85 |
| prose history, dates shuffled within register | 25 | 109 / 201 | +0.83 | +0.34 | 0.0005 | +0.85 |
| prose history, BCE only | 10 | 103 / 158 | +0.67 | -0.77 | 0.0190 | +0.65 |
| prose history, CE only | 15 | 66 / 82 | +0.11 | -0.78 | 0.1259 | +0.38 |
| narrative | 11 | 99 / 149 | +0.72 | -0.63 | 0.0055 | +0.72 |
| philosophy | 10 | 243 / 281 | -0.41 | -0.69 | 0.2664 | +0.31 |
| oratory | 8 | 231 / 256 | +0.24 | -0.88 | 0.0575 | +0.45 |
| Classical register | 17 | 19 / 28 | +0.79 | -0.68 | 0.0005 | +0.84 |
| Koine register | 25 | 87 / 92 | +0.35 | -0.71 | 0.0350 | +0.42 |
| Koine without Diodorus | 24 | 94 / 90 | +0.22 | -0.69 | 0.0605 | +0.32 |
| Atticizing register | 13 | 74 / 68 | -0.99 | -0.76 | 0.9620 | -0.19 |

Pairs of histories placed in the right order: 97% when one is BCE and one CE, 58% within BCE (p 0.27), 74% within CE (p 0.011). Leaving out any one text gives rho 0.75 to 0.86. The control is strong for prose history and the Classical register, weak for Koine, and absent for philosophy, oratory and the Atticizers.

Guessing each text's register average, with no language, gives an error of 104 years in prose history, against 109 for the model. Knowing only the register orders the histories at rho 0.65; the model reaches 0.85 (centered). Over all texts the register does better than the model (0.82 against 0.60). An earlier version of this page compared the model with a held-out register rule (rho .36), which leave-one-out bias makes look worse than it is.

## 2. A handbook index of nine features does not date Greek texts inside a genre

| | n | rho | p |
|---|---|---|---|
| prose_history | 25 | -0.25 | 0.888 |
| prose_history, non-Atticizing | 18 | -0.14 | 0.706 |
| prose_narrative | 11 | -0.66 | 0.985 |
| prose_philosophy | 10 | +0.64 | 0.023 |
| prose_oratory | 8 | +0.17 | 0.346 |
| all non-Atticizing | 47 | +0.40 | 0.003 |
| Koine | 25 | -0.36 | 0.962 |
| Classical | 17 | -0.04 | 0.566 |

It works across all non-Atticizing texts and in philosophy, not in history, narrative, oratory, or inside a register. Eight of the nine are documented in the literature (`run_documented.py` names the sources); without the ninth (kai over de) prose history gives -0.28 and the non-Atticizing texts +0.39. Men is rare only in the Gospels and the Septuagint (0 to 1 per 1,000 words; 2 Maccabees 5); the 22 other prose histories have 8 to 19 (mean 14.5 BCE, 12.7 CE), in agreement with Blomqvist 1969: 134.

## 3. Hebrew prophecy: no order recovered

| | n | error / baseline (years) | rho | rho expected by chance | p | centered rho |
|---|---|---|---|---|---|---|
| prophecy, 17 books | 17 | 111 / 105 | -0.98 | -0.95 | 0.5589 | -0.37 |
| at least 3 passages | 11 | 143 / 134 | -0.94 | -0.92 | 0.5689 | -0.35 |
| at least 5 passages | 8 | 97 / 114 | +0.50 | -0.90 | 0.0318 | +0.86 |
| tier 1a | 6 | 75 / 65 | -0.83 | -0.94 | 0.4579 | +0.60 |
| tiers 1a+1b | 10 | 99 / 91 | -0.24 | -0.90 | 0.1670 | +0.20 |
| tiers 1a+1b+2 | 14 | 86 / 81 | +0.14 | -0.93 | 0.1020 | +0.33 |
| sigma <= 20 | 7 | 75 / 71 | -0.29 | -0.93 | 0.1630 | +0.29 |
| sigma <= 30 | 13 | 81 / 85 | +0.31 | -0.94 | 0.0566 | +0.50 |
| before 586 | 8 | 70 / 66 | -0.96 | -0.91 | 0.6231 | -0.17 |
| 586 and later | 9 | 82 / 82 | -1.00 | -0.92 | 1.0000 | -0.79 |
| prophecy, core chapters | 17 | 112 / 105 | -0.92 | -0.95 | 0.4643 | -0.44 |

Ten subsets were tried; the smallest p does not survive that.

| Index, one-sided | rho | p |
|---|---|---|
| 12 criteria | +0.10 | 0.348 |
| 12 criteria, core chapters | +0.24 | 0.187 |
| 14 variant shares | +0.35 | 0.079 |
| 14 variant shares, core chapters | +0.41 | 0.049 |

Eight of the 12 criteria, and all 14 pairs, are listed as proposed late features in Young, Rezetko and Ehrensvard 2008, vol. 2, ch. 4. With only those (`run_documented.py`):

| Index, one-sided | rho | p | without disputed passages | p |
|---|---|---|---|---|
| all 12 criteria | +0.10 | 0.35 | +0.24 | 0.183 |
| the 8 documented criteria | +0.24 | 0.17 | +0.41 | 0.050 |
| the 8, pronouns counted once | +0.13 | 0.30 | +0.20 | 0.220 |


## 4. What could have been seen

Share of trials in which a planted change of Greek size (0.81 SDs per century, 95% 0.6 to 1.0) is detected in the 17 books:

| Change runs | direction learned | 12-criteria index |
|---|---|---|
| along the criteria | 17% | 100% |
| half-aligned (cosine .5) | 13% | 92% |
| cosine .3 | 14% | 61% |
| in a random direction | 16% | 6% |
| along the real early-to-late narrative shift | 17% | 14% |

So the learned method's silence says little, and the index sees only change that runs along it. The real narrative shift is mostly not of that kind (cosine 0.08 over all features, 0.55 within the 12). Amplitudes are not strictly comparable between languages.

## 5. Features that separate early from late narrative do not advance through prophecy at that rate

| Per century, one scale | narrative | expected in prophecy, by when change began | observed in prophecy (95%) |
|---|---|---|---|
| 12 criteria | 0.30 | 0.15 to 0.30 | 0.07 (-0.03 to 0.20) |
| 14 variant shares | 0.60 | 0.29 to 0.60 | 0.04 (-0.02 to 0.11) |

Clear for the share index under every assumption tried; not settled for the 12 criteria. Unplanned analysis. It relies on conventional dates for the histories.

## 6. Chronicles against its Samuel-Kings parallels

| | verse pairs | features as predicted | p |
|---|---|---|---|
| all | 412 | 9 of 10 | 0.0001 |
| without the spelling of David | 412 | 8 of 9 | 0.0006 |
| placebo: Kings // Isaiah 36-39 | 75 | 4 of 5 | 0.2505 |
| placebo: Kings // Jeremiah 52 | 36 | 0 of 2 | 1.0000 |
| placebo: 2 Samuel 22 // Psalm 18 | 47 | 1 of 4 | 1.0000 |

With content held fixed, the later work differs in the predicted direction. This is one pair of works, so date cannot be separated from author or scribe; the placebos are small.

## 7. Sources, neighbouring passages held out together

| | passages | accuracy | shuffled | corrected p |
|---|---|---|---|---|
| P vs JE | 106/73 | 0.89 | 0.50 | 0.010 |
| D vs P | 38/106 | 0.87 | 0.48 | 0.010 |
| D vs JE | 38/73 | 0.94 | 0.48 | 0.010 |
| H vs P in Leviticus | 12/21 | 0.80 | 0.39 | 0.065 |
| D code vs frame | 14/23 | 0.81 | 0.40 | 0.066 |
| Jeremiah prose vs oracles | 30/28 | 0.93 | 0.51 | 0.030 |
| Isaiah 1-39 vs 40-55 | 26/11 | 0.95 | 0.38 | 0.065 |
| Isaiah 40-55 vs 56-66 | 11/7 | 0.36 | 0.33 | 0.426 |
| Isaiah 40-55 vs Ezekiel | 11/51 | 0.99 | 0.42 | 0.014 |
| Chronicles vs Nehemiah | 69/15 | 0.66 | 0.44 | 0.080 |

Pre- against post-586 prophecy with whole books held out: 59% correct (p 0.23). P, JE and D also differ in genre, which is not excluded.

## 8. How many books?

Greek texts cut to Hebrew book sizes, planted change, share detected (range over eight draws):

| Change per century | 17 | 30 | 45 | 60 |
|---|---|---|---|---|
| 0.5 | 6% (5%-8%) | 9% (7%-12%) | 12% (8%-16%) | 19% (10%-34%) |
| 0.81 | 9% (6%-12%) | 18% (12%-30%) | 42% (32%-61%) | 69% (55%-90%) |
| 1.0 | 13% (8%-17%) | 36% (26%-50%) | 83% (69%-94%) | 98% (96%-100%) |

Curves fitted to the Hebrew books alone put 80% detection anywhere from 46 to 321 books. No single number is defensible.

## 9. Archaizing

A model trained on non-Atticizing texts dates the 13 Atticizing texts 202 years too early on average, but dates ordinary texts of the same period 101 years too early as well. Allowing for that, the difference is 89 years with a 95% interval of -23 to 221, so it is not established.

## 10. Can known imitators be told from genuinely old texts?

Planned in `PLAN_ARCHAIZING.md`, then revised after an independent review (see its amendments). 12 Atticizing authors against 13 Classical ones. AUC is the chance that a random imitator scores higher than a random old author; .5 means no difference.

### Mixture of older and later forms

| Whole works | AUC (95%) | p |
|---|---|---|
| All seven pairs | 0.87 (0.71 to 0.98) | 0.0013 |
| Four pairs that separate Classical from Koine | 0.80 (0.61 to 0.96) | 0.0079 |
| Ordinary Koine after 30 BCE instead of the old authors | 0.51 (0.29 to 0.72) | 0.9120 |

Imitators mix forms more than the genuinely old do (corrected p 0.006). **Mixture marks a late text, not an imitation:** ordinary Koine is just as mixed. It does not catch everyone: 3 of 12 imitators are no more mixed than Demosthenes, the second most mixed old author (7 of 12 if the limit is set by Aeneas Tacticus alone).

**Editors change these forms.** In 66 comparisons of two editions of the same work, the mixture score moved by a median of 0.03, but by more than .1 in 24% of them and by up to 0.40. The gap between the two groups is 0.17. The result is about modern editions; no manuscript evidence was consulted.

### Density of older forms

| Pairs | AUC, all old authors (95%) | p | without Herodotus | p |
|---|---|---|---|---|
| Forms Koine lost (ττ, γιγνομαι) | 0.31 (0.12 to 0.54) | 0.1176 | 0.26 | 0.043 |
| All four pairs that separate Classical from Koine | 0.37 (0.15 to 0.60) | 0.2747 | 0.31 | 0.132 |
| Forms already rare in Attic (ξυν, εσ) | 0.76 (0.55 to 0.94) | 0.0257 | 0.81 | 0.010 |
| All seven averaged | 0.53 (0.29 to 0.74) | 0.8051 | | |

The average is near .5 only because two opposite differences cancel. Imitators tend to use *fewer* of the forms that Koine lost, and *more* of the forms that were already rare in Attic. **So "density does not separate them" is not supported.** What holds is weaker: high density can be imitated. Aristides uses the older form every time in three of the pairs.

### Length

A stretch of 228 words, the length of the Song of the Sea, holds about 5 usable forms in Greek prose.

| Usable forms | 6 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|
| Mixture, AUC | 0.58 | 0.62 | 0.68 | 0.72 | 0.75 |

In stretches of 228 words the AUC is 0.57. Some mixture shows up in 18% of the imitators' stretches, 5% of old ones and 9% of ordinary later ones. So its absence from a short text says almost nothing. What limits the test is the number of usable forms, not of words.

### Classifiers

| | whole works | 228 words |
|---|---|---|
| Trained on other imitators and old authors, AUC | 0.92 (p 0.001) | 0.76 |
| Trained only on Classical and Koine, shown no imitator, AUC | 0.94 | |
| Imitators against ordinary later Koine, AUC | 0.85 (p 0.010) | 0.67 |
| Share landing on the old side: imitators | 33% | 43% |
| Share landing on the old side: ordinary later Koine | 6% | 22% |
| Share landing on the old side: genuinely old | 92% | 75% |

With securely dated texts of both periods to learn from, whole works by imitators can be told from old ones. Hebrew has no such reference corpus for early verse.

### Displacement and the version 5 statistics

Imitators are dated earlier than ordinary contemporaries, but not clearly so (p 0.053). By author, the link with strictness is rho -0.59, p 0.07, using codes assigned after the first results were seen: not established.

Version 5 said imitators could not be detected. It never measured mixture; it compared them with all other texts, late ones included; and it read scores well below .5 as failure. Its "incoherence" statistic looks strong (0.06) only until its three channels are put on one scale (0.38, p 0.32), so nothing is claimed from it. Part of the version 5 conclusion survives: mixture does not separate imitators from ordinary late prose.

Limits: the seven pairs come from general knowledge of Atticism, and they carry dialect as well as date. Greek prose spelling says nothing directly about Hebrew verse.

## 11. Analyses added for the article

Definitions in the last section of `PLAN.md`; code in `run_paper.py`. All tables of the article are written by `article/build_article_files.py`.

- **Pooling all 25 Hebrew books looks like dating and is genre.** Rho 0.57, p 0.004; with dates shuffled only within genre, p 0.16.
- **Distance between prophetic books does not grow with time.** Pairs on opposite sides of 586 are 11.9 apart on average, pairs on the same side 11.8; rho with years -0.01, p 0.49, 45 pairs. The two halves of prophecy, pooled, are 5.4 apart (2.4 to 8.0); P, JE and D are 11.3 to 11.6 from one another.
- **Wrong dates raise the floor** from 1.5 to 2.4 for a random error of 100 years.
- **Prose particles** follow date weakly in prophecy (rho 0.43, p 0.08). With them removed inside each fold the result is still null (p 0.47). Removing them from all books at once leaks the dates and gives a spurious rho of about .8.
- **Greek intervals.** A 95% interval for one text is plus or minus 424 years over the whole corpus, 331 within prose history.
- **Greek authorship.** With date, genre and register removed, works by one author resemble each other (0.20 against -0.02, p 0.0002).
- **Isaiah 1-39** is no more varied than other prophetic books; 31% of its passages lie nearer another book, against 31% in Ezekiel.
