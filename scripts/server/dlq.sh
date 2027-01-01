set -u; cd ~/flash-bench; mkdir -p qwen
for M in Qwen3-0.6B Qwen3-4B-Instruct-2507; do
  mkdir -p qwen/$M
  files=$(curl -s "https://www.modelscope.cn/api/v1/models/Qwen/$M/repo/files?Recursive=true" | ~/flash-bench/.venv/bin/python -c "import json,sys;print('\n'.join(f['Path'] for f in json.load(sys.stdin)['Data']['Files'] if f['Type']=='blob' and not f['Path'].startswith('.')))")
  for f in $files; do [ -s qwen/$M/$f ] || curl -sL --retry 5 -C - -o qwen/$M/$f "https://www.modelscope.cn/models/Qwen/$M/resolve/master/$f"; echo "$M $f $(stat -c %s qwen/$M/$f)"; done
done; echo DL_DONE
