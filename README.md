# What can linguistic dating detect?

Code and data for a study by Aaron Adair of whether language alone can date ancient texts, tested on Greek prose
with known dates and applied to the Hebrew Bible.

> **Use [`v6/`](v6/).** It corrects serious errors in `v5/`, the analysis submitted to *PLOS ONE* in August 2026 and
> withdrawn in December 2026. In v5 at least 16 of the 63 Greek texts were not the works they were labelled as, and
> several headline numbers do not hold.
>
> - [`v6/RESULTS.md`](v6/RESULTS.md): the findings
> - [`v6/CHANGES.md`](v6/CHANGES.md): what was wrong
> - [`v6/PLAN.md`](v6/PLAN.md): what was planned in advance, and what was amended after seeing results
>
> The Zenodo deposit (doi:10.5281/zenodo.21935201) still holds v5 until a new version is posted there.

Everything other than `v6/` is kept as a record. Do not cite its numbers.

## Version history

| Version | Claimed | Why it was dropped |
|---|---|---|
| v1 | Hebrew dates accurate to about 17 years | Each text was dated under a prior centred on its own accepted date |
| v2-v4 (`hebrew/`, `greek/`, `methods_paper*/`) | A positive date order in Hebrew (rho +.575), with P, D and JE after 586 BCE | It came from pooling books of different genres and eras |
| v5 (`v5/`) | No order within Hebrew prophecy; the corpus itself is the limit; about 79 books needed | Mislabelled Greek texts; the limit belongs to the method; the figure of 79 was not robust. The null within prophecy stands |
| **v6 (`v6/`)** | See `v6/RESULTS.md` | Current |

## Licences

Code: MIT (`LICENSE`). Greek tables: CC BY-SA 4.0, from the Perseus Digital Library and First1KGreek. Any table derived
from ETCBC/BHSA, including those in `hebrew/data/`: **CC BY-NC 4.0** (attribution required, no commercial use). Earlier
versions of this file gave the wrong licence for the Hebrew tables.
