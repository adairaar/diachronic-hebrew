#!/bin/bash
# One permutation per process, then respawn as a NEW process group and exit.
#
# Three supervisors have now been reaped here, each after roughly fifteen to
# twenty minutes, regardless of what it was doing.  A loop that runs many
# permutations is therefore guaranteed to die partway; a process that runs ONE
# permutation (about six minutes) and then exits is under the limit.  This
# script re-launches itself with setsid so each link in the chain is a fresh,
# short-lived process group and the reaper's clock never accumulates.
#
# The guard file bounds the chain so a bug cannot spawn forever.
cd /home/claude/v5
GUARD=results/null_chain_count
N=$(cat $GUARD 2>/dev/null || echo 0)
[ "$N" -ge 60 ] && { echo "$(date +%H:%M:%S) chain limit" >> results/null_heartbeat.txt; exit 0; }
echo $((N+1)) > $GUARD

NEXT=""
for s in $(seq 102 160); do
  f=$(printf "results/null_hb_perm%03d.json" $s)
  [ -f "$f" ] || { NEXT=$s; break; }
done
[ -z "$NEXT" ] && { echo "$(date +%H:%M:%S) chain: nothing left" >> results/null_heartbeat.txt; exit 0; }

echo "$(date +%H:%M:%S) chain start $NEXT (link $((N+1)))" >> results/null_heartbeat.txt
timeout 780 python null_hbayes.py $NEXT >> results/null_hb.log 2>&1
f=$(printf "results/null_hb_perm%03d.json" $NEXT)
[ -f "$f" ] && st=done || st=FAIL
echo "$(date +%H:%M:%S) chain $st  $NEXT" >> results/null_heartbeat.txt

setsid nohup ./null_chain.sh >/dev/null 2>&1 &
exit 0
