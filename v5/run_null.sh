#!/bin/bash
# Accumulate HBayes permutations one at a time.  Each writes its own JSON, so a
# kill costs at most the permutation in flight.
cd /home/claude/v5
for s in $(seq 2 24); do
  python null_hbayes.py $s >> results/null_hb.log 2>&1
done
echo "SWEEP DONE" >> results/null_hb.log
