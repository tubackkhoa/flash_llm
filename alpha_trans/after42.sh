#!/bin/sh
# After the full 42M run: does a one-direction (EN->VI only) 22M model beat the two-direction 22M at equal EN->VI examples?
cd ~/mt
until [ -f run42.done ]; do sleep 60; done
/opt/ai/venv/bin/python train_mt.py --name s22envi --d 384 --heads 6 --ff 1536 --enc 6 --dec 2 --dirs envi \
  --max_steps 12000 --hours 3 --eval_min 6 --compile 1 > s22envi.log 2>&1
echo AFTER42_DONE > after42.done
