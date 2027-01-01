#!/bin/sh
# Flash 41M (d512, MAMAMAMAMA, Muon): pretrain on all local data, anneal on chat, SFT. Same three steps as voice2.
set -eu
cd ~/flash-bench/minimind
P=~/flash-bench/.venv/bin/python
T="--optim muon --dtype bfloat16 --batch_size 8 --accum 4 --minutes 100000 --eval_every 1000 --save_minutes 20 --out_dir out"
mkdir -p dataset/vi_big out
[ -s dataset/vi_big/pretrain.bin ] || cat dataset/vi/pretrain.bin dataset/vi_mix/pretrain.bin > dataset/vi_big/pretrain.bin
# 32,768 tokens per step: 17,100 steps = 560M tokens, about one pass over vi + vi_mix (val = the last 2M tokens of vi_mix, as for voice2)
$P trainer/train_flash.py --mode pretrain $T --hidden 512 --intermediate 1408 --pattern MAMAMAMAMA --data_dir dataset/vi_big --max_steps 17100 --name f40_pretrain
# 1,190 steps = one pass over vi_chat2 (39M tokens)
$P trainer/train_flash.py --mode pretrain $T --init out/f40_pretrain.pth --data_dir dataset/vi_chat2 --max_steps 1190 --eval_every 400 --name f40_anneal
# 1,090 steps x 32 rows = one pass over the SFT rows
$P trainer/train_flash.py --mode sft $T --init out/f40_anneal.pth --data_dir dataset/vi --max_steps 1090 --eval_every 400 --name f40_voice
echo ALL_DONE
