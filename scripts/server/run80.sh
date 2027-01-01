#!/bin/sh
# Unattended: Flash 80M (d512, 20 layers) = f40 recipe with twice the depth, then two SFT variants, then bpc.
set -u
cd ~/flash-bench/minimind
V=/opt/ai/venv/bin/python; T=~/flash-bench/.venv/bin/python
A="--optim muon --dtype bfloat16 --batch_size 8 --accum 4 --minutes 100000 --save_minutes 20 --out_dir out"
mkdir -p logs
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
tr() { n=$1; shift; $T trainer/train_flash.py "$@" --name $n > logs/$n.log 2>&1; grep -E "^== |final" logs/$n.log | cut -c1-160; [ -s out/$n.pth ] || { log "$n failed"; tail -5 logs/$n.log; exit 1; }; }
log "1/4 pretrain f80 on vi + vi_mix (560M tokens, one pass)"
tr f80_pretrain --mode pretrain $A --hidden 512 --intermediate 1408 --pattern MAMAMAMAMAMAMAMAMAMA --data_dir dataset/vi_big --max_steps 17100 --eval_every 1000
log "2/4 anneal on vi_chat2 (39M tokens)"
tr f80_anneal --mode pretrain $A --init out/f80_pretrain.pth --data_dir dataset/vi_chat2 --max_steps 1190 --eval_every 400
log "3/4 SFT A: the original DeepSeek voice data only, as f40_voice2"
tr f80_voice --mode sft $A --init out/f80_anneal.pth --data_dir dataset/vi_voice --max_steps 310 --eval_every 100
log "4/4 SFT B: original data + the cleanest SEA-LION new conversations (no regen)"
$V - <<'PY'
import json, re
G = re.compile(r"luôn ở đây|lắng nghe|đồng hành|chia sẻ thêm|nếu bạn cần|nếu cần|hỗ trợ bạn|mình có thể giúp", re.I)
keep = []
for l in open("data_sea/new.jsonl", encoding="utf-8"):
    d = json.loads(l); R = [m["content"] for m in d["conversations"] if m["role"] == "assistant"]
    if R and all(len(r) <= 240 and not G.search(r) for r in R): keep.append(l)
print("clean new conversations:", len(keep))
L = open("dataset/vi_voice/sft.jsonl", encoding="utf-8").readlines() + keep
import random; random.Random(0).shuffle(L)
open("data_sea/mix80.jsonl", "w", encoding="utf-8").writelines(L)
PY
$V scripts/prepare_vi_data.py tokenize --skip_pretrain --sft_file data_sea/mix80.jsonl --sft_out dataset/vi_mix80 2>&1 | tail -1
S=$($V -c "import json;print(int(json.load(open('dataset/vi_mix80/sft_meta.json'))['rows']*0.9/32))")
log "SFT B: $S steps"
tr f80_mix --mode sft $A --init out/f80_anneal.pth --data_dir dataset/vi_mix80 --max_steps $S --eval_every 100
log eval
$V qwen_eval.py bpc out/f40_voice2.pth out/f80_voice.pth out/f80_mix.pth 2>&1 | grep -E "bits/char|^#"
log RUN80_DONE
