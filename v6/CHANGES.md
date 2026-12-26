# What was wrong in v5

**Greek corpus**
1. At least 16 of 63 texts were not the work named. "Maximus of Tyre" was Epicurus; "Chariton" was Alcinous; Aristotle's
   "Politics" was the *Metaphysics*; Theophrastus' "Characters" was *Historia Plantarum*; the "Life of Aesop" was the
   Planudean version. A partial fix in August never reached the table that was analysed.
2. The cleaner deleted running text after every note, deleted sentences containing common words such as λέγει, and
   kept quoted documents, tables of contents and apparatus.
3. Token count was used as a language feature. "Optatives" included nouns such as βασιλείαν.

**Hebrew extraction**
4. On a standard BHSA copy the extraction script silently dropped 17 of 25 books.
5. Two different feature tables were used in one paper, and one was never released.
6. `-ut` nouns included *death* and *sister*; weqatal included we-X-qatal; Genesis 6 was in both P and JE.

**Statistics**
7. The detection floor was called a property of the corpus. It is a property of the method and of the kind of change.
8. "79 books (55-136)" rested on resampling 18 books and one curve shape.
9. "Observed signal 0.59" in Hebrew was indistinguishable from zero.
10. Baselines included the text being predicted. Ranks mishandled ties and blanks. A deviance of 132,218 was a failed fit (187).
11. Values printed as Spearman's rho were Pearson's r. Leave-one-out correlations are negative under the null, which was not stated.
12. Some results came from a Bayesian model the paper said had been removed.
13. Greek texts were held out one at a time, leaving other works by the same author in training.

14. Imitators were said to be undetectable. The test compared them with all other texts, late ones included, read scores
    well below .5 as failure, and never measured the mixing of forms. Whole works by imitators do mix older and later forms
    more than genuinely old ones, though no more than ordinary late prose does (`RESULTS.md`, section 10).

**Not carried over:** the Bayesian model and everything taken from it; the source-affinity test; pooling and centering across registers;
principal-component regression. The interval widths, residual authorship and Isaiah 1-39 were redone (`RESULTS.md`, section 11).
