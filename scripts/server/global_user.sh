set -u
UV=~/dora-bench/uv-x86_64-unknown-linux-gnu/uv
export UV_CACHE_DIR=~/flash-bench/uvc UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=8 UV_LINK_MODE=copy
while [ ! -O /opt/ai ]; do sleep 2; done
[ -x /opt/ai/venv/bin/python ] || $UV venv --seed --python /usr/bin/python3.12 /opt/ai/venv
$UV pip install --python /opt/ai/venv/bin/python vllm transformers accelerate
echo "VENV_EXIT $?"
/opt/ai/venv/bin/python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, torch.cuda.is_available())"
