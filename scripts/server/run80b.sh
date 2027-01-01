#!/bin/sh
# Unattended, after run80.sh: (C) SFT B polished on the DeepSeek data only (100 steps), then bpc.
# DPO (DeepSeek chosen vs SEA-LION rejected) was dropped: on f40 it scored 44%/34% (beta 0.1) and 44%/56% (gentle) vs f40_voice2.
set -u
cd ~/flash-bench/minimind
V=/opt/ai/venv/bin/python; T=~/flash-bench/.venv/bin/python
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
until grep -q RUN80_DONE run80.log; do grep -q "failed" run80.log && { log "run80 failed"; exit 1; }; sleep 60; done
log "C: polish f80_mix on the DeepSeek data (100 steps, lr 2e-4)"
$T trainer/train_flash.py --mode sft --optim muon --dtype bfloat16 --batch_size 8 --accum 4 --minutes 100000 --save_minutes 20 \
   --out_dir out --init out/f80_mix.pth --data_dir dataset/vi_voice --max_steps 100 --lr 2e-4 --eval_every 50 --name f80_mix2 > logs/f80_mix2.log 2>&1
grep -E "^== done" logs/f80_mix2.log
$V qwen_eval.py bpc out/f80_mix2.pth 2>&1 | grep -E "bits/char"
log RUN80B_DONE
