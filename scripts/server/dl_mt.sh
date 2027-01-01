#!/bin/sh
# Unattended: raw EN-VI parallel data (OPUS) + the Hy-MT3-1.8B teacher (Apache-2.0).
set -u
mkdir -p ~/mt/raw && cd ~/mt/raw
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
/opt/ai/venv/bin/pip install -q sacrebleu ctranslate2 2>&1 | tail -1
for c in OpenSubtitles/v2018 TED2020/v1 Tatoeba/v2023-04-12 QED/v2.0a CCMatrix/v1; do
  n=$(echo $c | cut -d/ -f1)
  [ -s $n.en ] && continue
  for t in 1 2 3; do curl -sfL -m 3600 -o $n.zip https://object.pouta.csc.fi/OPUS-$c/moses/en-vi.txt.zip && break; sleep 10; done
  unzip -o -q $n.zip -d $n.d && mv $n.d/*.en-vi.en $n.en && mv $n.d/*.en-vi.vi $n.vi && rm -rf $n.zip $n.d
  log "$n: $(wc -l < $n.en) pairs"
done
log "teacher"
/opt/ai/venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('tencent/Hy-MT3-1.8B', local_dir='/opt/ai/models/Hy-MT3-1.8B'))" 2>&1 | tail -1
du -sh /opt/ai/models/Hy-MT3-1.8B
log MT_DL_DONE
