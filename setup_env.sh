#!/usr/bin/env bash
# Creates an isolated conda environment for castle_retrieval.ipynb
# Run once:  bash setup_env.sh
# Takes ~5-10 minutes (CLIP build from source is the slow step)

set -euo pipefail

ENV="mos_retrieval"
PY="3.11"

# ── 1. Create env ─────────────────────────────────────────────────────────────
if conda env list | grep -q "^${ENV} "; then
    echo "[1/6] Environment '${ENV}' already exists — skipping creation."
else
    echo "[1/6] Creating conda environment '${ENV}' (Python ${PY})..."
    conda create -y -n "$ENV" python="$PY"
fi

# ── 2. PyTorch (MPS-enabled on Apple Silicon, plain CPU elsewhere) ────────────
echo "[2/6] Installing PyTorch..."
conda run -n "$ENV" pip install torch torchvision

# ── 3. FAISS — use conda-forge for reliable macOS arm64 build ─────────────────
echo "[3/6] Installing faiss-cpu..."
conda install -y -n "$ENV" -c conda-forge faiss-cpu

# ── 4. Pure-pip packages ──────────────────────────────────────────────────────
echo "[4/6] Installing pip packages (rank_bm25, ftfy, tqdm, numpy, pillow)..."
conda run -n "$ENV" pip install rank_bm25 ftfy regex tqdm numpy pillow

# ── 5. CLIP (builds from GitHub — takes 2-4 minutes) ─────────────────────────
echo "[5/6] Installing CLIP from GitHub..."
conda run -n "$ENV" pip install git+https://github.com/openai/CLIP.git

# ── 6. Register as Jupyter kernel ─────────────────────────────────────────────
echo "[6/6] Registering Jupyter kernel..."
conda run -n "$ENV" pip install ipykernel
conda run -n "$ENV" python -m ipykernel install --user \
    --name "$ENV" --display-name "MOS Retrieval (py3.11)"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Done.  Open castle_retrieval.ipynb in VS Code and select kernel:"
echo "  'MOS Retrieval (py3.11)'"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
