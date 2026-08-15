# Linear-model comparison arm

These scripts implement the penalized linear (L2 / Tikhonov) estimator described
in §2.3 of the paper as the *primary* estimator, with HBayes as the confirmatory
arm. They are kept out of the main `v5/` tree so that nothing in the HBayes
pipeline can import them by accident; they are here rather than deleted because
the paper cites their output and a submission needs runnable provenance.

  within_genre_test.py   §3.1 within-genre recovery table
  null_ridge.py          §3.1 structural null, 500 within-genre permutations
  null_ridge.json        its stored output

Both expect to be run from `v5/` (they resolve sibling modules by path), so
invoke as e.g. `python v5/linear_comparison/within_genre_test.py` only after
checking the `H = os.path.dirname(...)` resolution at the top of each file.
  displacement.py        §3.4 archaizing displacement, net of regression to mean
  strictness.py          §3.4 strictness coding and the rank correlation
  displacement_greek.json  stored output of the above
