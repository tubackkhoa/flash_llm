#!/bin/sh
# stop the "new conversations" step after 3 hours; pipe_sea.sh then goes on to the SFT
cd ~/flash-bench/minimind
until grep -q "3/4 new" pipe_sea.log; do sleep 60; done
sleep 60
P=$(ps -eo pid,args | awk '$3 ~ /gen_teacher.py$/ && $4=="new" {print $1}' | head -1)
echo "$(date) gen new pid=$P"
[ -n "$P" ] || exit 0
sleep 10740
K=$(ps -o pid= --ppid "$P")
echo "$(date) stopping $P (children: $K)"
kill "$P"; sleep 60
for k in $K; do kill "$k" 2>/dev/null; done
echo "$(date) done: $(wc -l < data_sea/new.jsonl) new conversations"
