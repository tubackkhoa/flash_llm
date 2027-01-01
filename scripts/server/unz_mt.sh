#!/bin/sh
cd ~/mt/raw
until grep -q "teacher" ~/flash-bench/dl_mt.log; do sleep 20; done
for n in OpenSubtitles TED2020 Tatoeba QED CCMatrix; do
  [ -s $n.en ] && continue
  /opt/ai/venv/bin/python -m zipfile -e $n.zip $n.d && mv $n.d/*.en-vi.en $n.en && mv $n.d/*.en-vi.vi $n.vi && rm -rf $n.zip $n.d
  echo "$n: $(wc -l < $n.en) pairs"
done
echo UNZ_DONE
