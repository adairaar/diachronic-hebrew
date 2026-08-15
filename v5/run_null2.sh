#!/bin/bash
# Permutations are independent and each writes its own JSON, so they can run
# concurrently.  Four at a time: the box has more cores than that, but each fit
# is memory-hungry and oversubscribing made the serial version slower than its
# own estimate.  A heartbeat file records that the loop is alive, because the
# previous run died silently and the log looked identical to a slow run.
cd /home/claude/v5
for s in 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22; do
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do sleep 10; done
  ( python null_hbayes.py $s >> results/null_hb.log 2>&1 ) &
  date +"%H:%M:%S launched perm $s" >> results/null_heartbeat.txt
done
wait
echo "SWEEP DONE $(date +%H:%M:%S)" >> results/null_heartbeat.txt
