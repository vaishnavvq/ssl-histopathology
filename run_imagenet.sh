#!/bin/bash
mkdir -p logs
LR=3e-4
for seed in 0 1 2; do
  python src/train_baseline.py --pretrained --lr $LR --pct 1   --seed $seed --epochs 100
  python src/train_baseline.py --pretrained --lr $LR --pct 5   --seed $seed --epochs 50
  if [ $seed -ne 0 ]; then
    python src/train_baseline.py --pretrained --lr $LR --pct 10 --seed $seed --epochs 30
  fi
  python src/train_baseline.py --pretrained --lr $LR --pct 100 --seed $seed --epochs 10
done