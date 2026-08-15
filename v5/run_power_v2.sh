#!/bin/bash
# Hebrew power cells only.  The Greek cells are untouched by the Hebrew
# extraction fix, so re-running them would burn time to reproduce themselves.
cd /home/claude/v5
export HEB_FEATURES=/home/claude/big_features_500_v2.csv
for n in 8 10 12 14 16 18; do
  python power_curve.py hebrew $n 12 >> results/power_v2/run.log 2>&1
done
echo "POWER V2 DONE" >> results/power_v2/run.log
