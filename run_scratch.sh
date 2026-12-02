#!/bin/bash
mkdir -p logs
for seed in 0 1 2; do
  python src/train_baseline.py --pct 1   --seed $seed --epochs 100
  python src/train_baseline.py --pct 5   --seed $seed --epochs 50
  python src/train_baseline.py --pct 10  --seed $seed --epochs 30
  python src/train_baseline.py --pct 100 --seed $seed --epochs 10
done