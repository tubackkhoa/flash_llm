#!/bin/sh
# Same data, same number of steps (about one pass over both directions): which is the smallest model that keeps the quality?
cd ~/mt
P=/opt/ai/venv/bin/python; C="--max_steps 24000 --hours 9 --eval_min 8 --compile 1"
$P train_mt.py --name s11 --d 256 --heads 4 --ff 1024 --enc 6 --dec 2 $C > s11.log 2>&1
$P train_mt.py --name s22 --d 384 --heads 6 --ff 1536 --enc 6 --dec 2 $C > s22.log 2>&1
$P train_mt.py --name s42 --d 512 --heads 8 --ff 2048 --enc 8 --dec 2 $C > s42.log 2>&1
echo SWEEP_DONE > sweep.done
