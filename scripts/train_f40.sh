#!/bin/sh
# Flash 41M (d512, MAMAMAMAMA, Muon, PyTorch on a CUDA GPU): the same three steps as voice2.
# About 3.6 hours on an RTX PRO 4000 (24 GB). Run from the repo root: sh scripts/train_f40.sh
set -eu
P=${PYTHON:-python}
T="--optim muon --dtype bfloat16 --batch_size 8 --accum 4 --minutes 100000 --eval_every 1000 --save_minutes 20 --out_dir out"
mkdir -p dataset/vi_big out
[ -s dataset/vi_big/pretrain.bin ] || cat dataset/vi/pretrain.bin dataset/vi_mix/pretrain.bin > dataset/vi_big/pretrain.bin
# 32,768 tokens per step: 17,100 steps = 560M tokens, about one pass over vi + vi_mix (val = the last 2M tokens of vi_mix, as for voice2)
$P trainer/train_flash.py --mode pretrain $T --hidden 512 --intermediate 1408 --pattern MAMAMAMAMA --data_dir dataset/vi_big --max_steps 17100 --name f40_pretrain
# 1,190 steps = one pass over vi_chat2 (39M tokens)
$P trainer/train_flash.py --mode pretrain $T --init out/f40_pretrain.pth --data_dir dataset/vi_chat2 --max_steps 1190 --eval_every 400 --name f40_anneal
# voice SFT (the data voice2 was tuned on): 310 steps x 32 rows = 10.2M tokens, as for voice2
$P trainer/train_flash.py --mode sft $T --init out/f40_anneal.pth --data_dir dataset/vi/distill --max_steps 310 --eval_every 100 --name f40_voice2
echo ALL_DONE
