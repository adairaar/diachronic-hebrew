#!/bin/bash
cd /home/claude/v5
export HEB_FEATURES=/home/claude/big_features_500_v2.csv
python anchor_error.py > results/anchor_error.log 2>&1
echo DONE >> results/anchor_error.log
