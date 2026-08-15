#!/bin/bash
cd /home/claude/v5
export HEB_FEATURES=/home/claude/big_features_500_v2.csv
python detectability.py hebrew > results/floor_v2.log 2>&1
mv results/detectability_hebrew.json results/detectability_hebrew_v2.json
echo "FLOOR V2 DONE" >> results/floor_v2.log
