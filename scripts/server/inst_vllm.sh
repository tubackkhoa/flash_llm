set -u
cd ~/flash-bench
UV=~/dora-bench/uv-x86_64-unknown-linux-gnu/uv
export UV_CACHE_DIR=~/flash-bench/uvc UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=8
[ -x vllm-venv/bin/python ] || $UV venv --python 3.12 vllm-venv
$UV pip install --python vllm-venv/bin/python vllm
echo "EXIT $?"
vllm-venv/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
echo VLLM_DONE
