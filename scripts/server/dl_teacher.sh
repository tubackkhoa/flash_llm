set -u
R=aisingapore/Qwen-SEA-LION-v5-9B-INT4; D=/opt/ai/models/Qwen-SEA-LION-v5-9B-INT4; mkdir -p $D
files=$(curl -s "https://huggingface.co/api/models/$R" | /opt/ai/venv/bin/python -c "import json,sys;print('\n'.join(s['rfilename'] for s in json.load(sys.stdin)['siblings'] if not s['rfilename'].startswith('.')))")
for f in $files; do mkdir -p "$D/$(dirname $f)"; curl -sL --retry 8 -C - -o "$D/$f" "https://huggingface.co/$R/resolve/main/$f"; echo "$f $(stat -c %s $D/$f)"; done
du -sh $D; echo DL_DONE
