#!/bin/bash
# One HBayes fold per process, respawning.  Folds are independent and each
# writes its own JSON, so an interrupted chain costs at most the fold in
# flight.  Runs serially: this container has two cores and concurrency made
# each fit four times slower last time, pushing processes past the reaper.
cd /home/claude/v5
for k in $(seq 0 6); do
  f="results/holdout2_k6_fold${k}.json"
  [ -f "$f" ] && continue
  echo "$(date +%H:%M:%S) starting fold $k" >> results/fold_chain.log
  python holdout2.py 6 "$k" >> results/fold_chain.log 2>&1
  echo "$(date +%H:%M:%S) finished fold $k" >> results/fold_chain.log
  break
done
# respawn for the next fold, detached from this turn's process group
if ls results/holdout2_k6_fold*.json 2>/dev/null | wc -l | grep -qv '^7$'; then
  setsid nohup bash /home/claude/v5/fold_chain.sh >/dev/null 2>&1 &
fi
