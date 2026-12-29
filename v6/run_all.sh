#!/bin/bash
# Rebuild everything.  Usage: ./run_all.sh <canonical-greekLit> <First1KGreek> [bhsa/tf/2021]     (about 20 minutes on two cores)
set -euo pipefail; cd "$(dirname "$0")"
python3 core.py                                   # self-test of the estimator
python3 corpus/make_spec.py
python3 corpus/build_greek.py "$1" "$2"           # stops if any text fails its identity check
python3 hebrew_extract.py ${3:-}
python3 run_greek.py; python3 run_hebrew.py; python3 run_extra.py; python3 run_paper.py; python3 run_documented.py; python3 run_archaizing.py; python3 edition_check.py "$1" "$2"
python3 make_results.py; python3 figures.py
