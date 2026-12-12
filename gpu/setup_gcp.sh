#!/bin/bash
# One-time setup of the GCP VM for DECA, MICA and SMIRK inference. NOT yet run anywhere: every step ends with an
# import check, and the first real run is the smoke test at the bottom (3 views, then the reprojection check).
#
# Expected before running (the PI, by hand):
#   - FLAME2020.zip downloaded with your own FLAME account (flame.is.tue.mpg.de) and copied to $ASSETS/FLAME2020.zip.
#     The licence forbids redistribution: keep it in your own bucket, do not commit it.
#   - The bundle (src/export_bundle.py) copied to $BUNDLE.
# Pinned to SMIRK's requirements (python 3.9, torch 2.0.1) for all three methods, with the CUDA 11.8 build: the L4
# (Ada, sm_89) needs CUDA >= 11.8, cu117 has no sm_89 kernels. Wheels checked 2026-11-06: torch-2.0.1+cu118 cp39,
# torchvision-0.15.2+cu118 cp39, pytorch3d-0.7.4 cp39 under py39_cu118_pyt201. DECA's original pins (torch 1.6) do
# not support current GPUs. The driver of the image (580, CUDA 12.9) runs cu118 wheels (driver is backward compatible).
set -euo pipefail
trap 'echo "setup_gcp.sh FAILED at line $LINENO: $BASH_COMMAND" >&2' ERR
WORK=${WORK:-$HOME/mriface}
ASSETS=${ASSETS:-$WORK/assets}
BUNDLE=${BUNDLE:-$WORK/bundle}
CODE=${CODE:-$WORK/code}          # copy of this repository's gpu/ folder
mkdir -p "$WORK/repos" "$ASSETS"
cd "$WORK/repos"

# --- repositories (pin the commit you get and write it into the run log) ---
[ -d DECA ] || git clone https://github.com/yfeng95/DECA.git
[ -d MICA ] || git clone https://github.com/Zielon/MICA.git
[ -d smirk ] || git clone https://github.com/georgeretsi/smirk.git
for r in DECA MICA smirk; do echo "$r $(git -C $r rev-parse HEAD)"; done | tee "$WORK/repo_commits.txt"

# --- environment ---
# The Deep Learning VM images of the cu12x families ship no conda: install Miniforge into $WORK if conda is missing.
if ! command -v conda >/dev/null 2>&1; then
  if [ ! -x "$WORK/miniforge3/bin/conda" ]; then
    curl -fsSL -o "$WORK/miniforge.sh" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash "$WORK/miniforge.sh" -b -p "$WORK/miniforge3"
  fi
  export PATH="$WORK/miniforge3/bin:$PATH"
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q '^faceeval ' || conda create -y -n faceeval python=3.9
conda activate faceeval
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r smirk/requirements.txt
pip install --no-index --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py39_cu118_pyt201/download.html
pip install gdown insightface==0.7.3 onnxruntime-gpu loguru yacs trimesh face-alignment kornia "numpy==1.22.4"
python -c "import torch, pytorch3d; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# --- assets: FLAME2020 into each repo's expected path ---
# FLAME 2020 either as the zip from your FLAME account or already unpacked from the private bucket (data/ mirror).
if [ -f "$ASSETS/FLAME2020.zip" ]; then unzip -o -q "$ASSETS/FLAME2020.zip" -d "$ASSETS/FLAME2020"; fi
GM=$(find "$ASSETS/FLAME2020" "${DATA_ROOT:-$WORK/data}/datasets/face-models/flame/2020" -name generic_model.pkl 2>/dev/null | head -1 || true)
test -n "$GM" || { echo "missing FLAME2020 generic_model.pkl"; exit 1; }
cp "$GM" DECA/data/generic_model.pkl
mkdir -p MICA/data/FLAME2020 smirk/assets/FLAME2020 && cp "$GM" MICA/data/FLAME2020/ && cp "$GM" smirk/assets/FLAME2020/
# DECA model weights (from DECA's fetch_data.sh) and MICA weights (from MICA's install.sh) are fetched by their own
# scripts; run only the non-interactive download lines of those scripts, or copy deca_model.tar / mica.tar from the
# local clones (DECA/data/deca_model.tar, MICA/data/pretrained/mica.tar).
[ -f "$ASSETS/deca_model.tar" ] && cp -n "$ASSETS/deca_model.tar" DECA/data/
[ -f "$ASSETS/mica.tar" ] && mkdir -p MICA/data/pretrained && cp -n "$ASSETS/mica.tar" MICA/data/pretrained/
test -f DECA/data/deca_model.tar || { echo "missing deca_model.tar"; exit 1; }
test -f MICA/data/pretrained/mica.tar || { echo "missing mica.tar"; exit 1; }
mkdir -p smirk/pretrained_models
[ -f smirk/pretrained_models/SMIRK_em1.pt ] || gdown --id 1T65uEd9dVLHgVw5KiUYL66NUee-MCzoE -O smirk/pretrained_models/

export DECA_REPO=$WORK/repos/DECA MICA_REPO=$WORK/repos/MICA SMIRK_REPO=$WORK/repos/smirk
export SMIRK_CKPT=$WORK/repos/smirk/pretrained_models/SMIRK_em1.pt

# --- smoke test: one scan, all methods, then the coordinate sanity check ---
# python $CODE/run_deca.py  $BUNDLE && python $CODE/common.py $BUNDLE deca
# python $CODE/run_mica.py  $BUNDLE && python $CODE/common.py $BUNDLE mica
# python $CODE/run_smirk.py $BUNDLE && python $CODE/common.py $BUNDLE smirk
# Expect median landmark distance of a few px. Tens of px = a coordinate bug: stop and send me the json.
# Each runner prints peak_gpu_mem_mb per scan: send those numbers too (they size the next VM).
echo "setup done"
