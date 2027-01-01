#!/bin/sh
# Full run of the chosen size (41.8M), continuing from the sweep checkpoint: 4 more passes with a fresh data order.
cd ~/mt
/opt/ai/venv/bin/python train_mt.py --name mt42 --d 512 --heads 8 --ff 2048 --enc 8 --dec 2 --init out/s42.pt \
  --lr 7e-4 --warmup 1500 --max_steps 96000 --hours 6 --eval_min 15 --compile 1 --seed 1 > mt42.log 2>&1
echo RUN42_DONE > run42.done
