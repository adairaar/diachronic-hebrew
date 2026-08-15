#!/bin/bash
# One fit per process, respawning.  The queue is ordered so that the cheapest
# informative comparison lands first: three seeds at 24k establishes whether
# seed noise alone explains the spread, before any long schedule is paid for.
cd /home/claude/v5
QUEUE="24000:0 24000:1 24000:2 48000:0 48000:1 48000:2 96000:0 96000:1 96000:2 192000:0 192000:1"
for job in $QUEUE; do
  s="${job%%:*}"; d="${job##*:}"
  if grep -q "\"steps\": $s, \"seed\": $d," results/convergence.jsonl 2>/dev/null; then
    continue
  fi
  echo "$(date +%H:%M:%S) start steps=$s seed=$d" >> results/conv_chain.log
  python convergence.py "$s" "$d" >> results/conv_chain.log 2>&1
  echo "$(date +%H:%M:%S) done  steps=$s seed=$d" >> results/conv_chain.log
  break
done
# respawn unless the queue is exhausted
n=$(wc -l < results/convergence.jsonl 2>/dev/null || echo 0)
if [ "$n" -lt 11 ]; then
  setsid nohup bash /home/claude/v5/conv_chain.sh >/dev/null 2>&1 &
fi
