#!/bin/sh
# Unattended: teacher SEA-LION v5 9B -> new SFT data -> retrain the 40M (from f40_anneal) -> compare.
set -u
cd ~/flash-bench/minimind
V=/opt/ai/venv/bin/python; T=~/flash-bench/.venv/bin/python
M=/opt/ai/models/Qwen-SEA-LION-v5-9B-INT4
mkdir -p data_sea
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
until grep -q DL_DONE ~/flash-bench/dl_teacher.log; do sleep 30; done; log "teacher downloaded: $(du -sh $M | cut -f1)"
[ -s ~/flash-bench/tb_done2 ] || { (cd ~/flash-bench && $V tbench.py $M 0.55 8 2>&1 | grep -E "^TB|^---|^[UD]: |Error" > tbench_sea.log); cat ~/flash-bench/tbench_sea.log; echo ok > ~/flash-bench/tb_done2; }
sft() {  # $1 jsonl, $2 dataset dir, $3 name, $4 epochs
  $V -c "import random,sys;L=open('$1').readlines();random.Random(0).shuffle(L);open('$1.shuf','w').writelines(L)"
  $V scripts/prepare_vi_data.py tokenize --skip_pretrain --sft_file $1.shuf --sft_out $2 2>&1 | tail -1
  S=$($V -c "import json;print(max(50,int(json.load(open('$2/sft_meta.json'))['rows']*$4/32)))")
  log "SFT $3: $S steps"
  $T trainer/train_flash.py --mode sft --optim muon --dtype bfloat16 --batch_size 8 --accum 4 --minutes 100000 --eval_every 200 \
     --save_minutes 20 --out_dir out --init out/f40_anneal.pth --data_dir $2 --max_steps $S --name $3 2>&1 | grep -E "^== |final" | cut -c1-200
}
log "1/4 regen: the old voice SFT conversations, every reply rewritten by the teacher"
$V gen_teacher.py regen $M --src dataset/vi_voice/sft.jsonl --out data_sea/regen.jsonl 2>&1 | grep -E "^regen|Error|Traceback" | tail -3
[ -s data_sea/regen.jsonl ] || { log "regen failed"; exit 1; }
log "2/4 SFT 40M on the regen data (same size and epochs as voice2)"
sft data_sea/regen.jsonl dataset/vi_sea_regen f40_sea 0.9
log "3/4 new conversations, teacher plays users of every age (6 hours at most)"
$V gen_teacher.py new $M --n 80000 --hours 6 --out data_sea/new.jsonl 2>&1 | grep -E "^new|Error|Traceback" | tail -3
[ -s data_sea/new.jsonl ] || { log "new failed"; exit 1; }
log "4/4 SFT 40M on old + regen + new"
cat dataset/vi_voice/sft.jsonl data_sea/regen.jsonl data_sea/new.jsonl > data_sea/big.jsonl
sft data_sea/big.jsonl dataset/vi_sea_big f40_sea_big 1.0
log "eval"
$V qwen_eval.py bpc out/f40_voice2.pth out/f40_sea.pth out/f40_sea_big.pth 2>&1 | grep -E "bits/char|^#"
log PIPE_DONE
