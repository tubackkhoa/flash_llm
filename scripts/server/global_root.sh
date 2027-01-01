set -u
export DEBIAN_FRONTEND=noninteractive
mkdir -p /opt/ai && chown "$SUDO_USER:$SUDO_USER" /opt/ai
cat > /etc/profile.d/ai.sh <<'X'
# shared AI stack: CUDA toolkit + one Python env (PyTorch, vLLM, transformers) for every project
export CUDA_HOME=/usr/local/cuda
case ":$PATH:" in *":/opt/ai/venv/bin:"*) ;; *) export PATH=/opt/ai/venv/bin:/usr/local/cuda/bin:$PATH ;; esac
X
grep -q "profile.d/ai.sh" /etc/bash.bashrc || echo '[ -f /etc/profile.d/ai.sh ] && . /etc/profile.d/ai.sh' >> /etc/bash.bashrc
echo SETUP_OK
# CUDA toolkit from NVIDIA's WSL repo (toolkit only: the driver comes from Windows)
cd /tmp && curl -sL --retry 5 -o cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb && dpkg -i cuda-keyring.deb
apt-get update -o Acquire::Retries=5 && apt-get install -y -o Acquire::Retries=5 cuda-toolkit-13-0
echo "CUDA_EXIT $?"; /usr/local/cuda/bin/nvcc --version | tail -2
