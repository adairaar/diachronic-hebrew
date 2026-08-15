#!/bin/bash
# Serial, and self-healing.
#
# Two failures taught this shape.  The first loop died silently after perm 5 and
# I reported a stale log as progress for an hour.  The second ran four at a time,
# which stretched each fit from 6 minutes to 22 and pushed the batch past
# whatever reaps long processes here -- perms 10 to 13 launched and vanished.
# Serial fits finish in about 6 minutes, which is the configuration that has
# actually survived.
#
# The loop re-checks which permutations are missing on every pass, so a killed
# run is simply retried on the next pass rather than lost.  A heartbeat line is
# written before and after each attempt, so "alive but slow" and "dead" are
# distinguishable without inspecting the process table.
cd /home/claude/v5
# DISJOINT SEED RANGE.  The permutation is a pure function of the seed --
# np.random.default_rng(s) -- so seed 10 here and seed 10 on another machine
# produce the identical shuffle of the anchors.  Two machines running the same
# seeds are replicates of one draw, not two draws, and unioning them would
# double-count.  Colab holds 10-22; this box takes 100+ so the union is a
# genuine enlargement of the null.
WANT="$(seq 100 140)"
for pass in 1 2 3 4 5 6 7 8; do
  for s in $WANT; do
    f=$(printf "results/null_hb_perm%03d.json" $s)
    [ -f "$f" ] && continue
    echo "$(date +%H:%M:%S) pass $pass start $s" >> results/null_heartbeat.txt
    timeout 900 python null_hbayes.py $s >> results/null_hb.log 2>&1
    if [ -f "$f" ]; then
      echo "$(date +%H:%M:%S) pass $pass  done $s" >> results/null_heartbeat.txt
    else
      echo "$(date +%H:%M:%S) pass $pass  FAIL $s" >> results/null_heartbeat.txt
    fi
  done
done
echo "$(date +%H:%M:%S) SUPERVISOR EXIT ($(ls results/null_hb_perm*.json|wc -l) done)" >> results/null_heartbeat.txt
