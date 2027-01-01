#!/bin/sh
# After the training jobs: score two larger candidate teachers on the same test sentences.
cd ~/mt
/opt/ai/venv/bin/python -I -c "
from huggingface_hub import snapshot_download
snapshot_download('tencent/Hy-MT3-7B-FP8', local_dir='/opt/ai/models/Hy-MT3-7B-FP8')
print('DL_OK')" > dl_hymt7.log 2>&1
until [ -f after42.done ]; do sleep 60; done
/opt/ai/venv/bin/python llm_bench.py /opt/ai/models/Hy-MT3-7B-FP8 Hy-MT3-7B > llm_hymt7.log 2>&1
/opt/ai/venv/bin/python llm_bench.py /opt/ai/models/Qwen-SEA-LION-v5-9B-INT4 SEA-LION-9B > llm_sealion.log 2>&1
echo TEACH_DONE > after_teach.done
