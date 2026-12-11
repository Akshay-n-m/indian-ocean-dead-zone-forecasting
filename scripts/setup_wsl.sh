#!/usr/bin/env bash
# One-time setup INSIDE WSL2 Ubuntu. Run from the project folder:
#     bash scripts/setup_wsl.sh
# Installs: C++ compiler with OpenMP, CUDA toolkit (nvcc) for WSL, Python venv + packages.
# Do NOT install an NVIDIA *driver* inside WSL - the Windows driver is used automatically.
set -euo pipefail
cd "$(dirname "$0")/.."

# ask for the password once, up front; keep sudo alive until the script ends
sudo -v
( while true; do sudo -n true; sleep 60; kill -0 "$$" 2>/dev/null || exit; done ) 2>/dev/null &
APT="sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt-get -y -q"

echo "== 1/4 system packages"
$APT update
$APT install build-essential python3-venv python3-pip wget git

echo "== 2/4 CUDA toolkit for WSL-Ubuntu"
if ! command -v nvcc >/dev/null && [[ ! -x /usr/local/cuda/bin/nvcc ]]; then
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i cuda-keyring_1.1-1_all.deb
    rm cuda-keyring_1.1-1_all.deb
    $APT update
    $APT install cuda-toolkit
fi
grep -q "/usr/local/cuda/bin" ~/.bashrc || echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
export PATH=/usr/local/cuda/bin:$PATH

echo "== 3/4 Python environment (~/.venvs/dzp)"
python3 -m venv ~/.venvs/dzp
source ~/.venvs/dzp/bin/activate
pip install --upgrade pip
# slow/unstable connections: long timeout, many retries, resume partial downloads
PIPNET="--timeout 120 --retries 20 --resume-retries 100"
pip install $PIPNET torch          # largest download (~0.5 GB + ~2.5 GB of NVIDIA libraries)
pip install $PIPNET -r requirements.txt

echo "== 4/4 checks"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || echo "!! nvidia-smi failed: update your Windows NVIDIA driver"
nvcc --version | tail -1
g++ --version | head -1
python -c "import torch; print('PyTorch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo
echo "Setup complete. Next:"
echo "  source ~/.venvs/dzp/bin/activate"
echo "  SYNTHETIC=1 QUICK=1 bash run_all.sh      # smoke test"
echo "  copernicusmarine login                   # then the real run:"
echo "  bash run_all.sh"
