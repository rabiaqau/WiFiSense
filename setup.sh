#!/bin/bash
# WiFiSense project setup script
# Run this once from the Final_project_CV folder:
#   bash setup.sh

set -e  # stop on first error

echo "================================================"
echo "  WiFiSense — environment setup"
echo "================================================"

# 1. Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo "[1/3] Creating virtual environment..."
    python3 -m venv .venv
else
    echo "[1/3] Virtual environment already exists, skipping."
fi

# 2. Activate and install dependencies
echo "[2/3] Installing dependencies..."
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt

# 3. Confirm everything is importable
echo "[3/3] Verifying install..."
python3 -c "import torch, numpy, sklearn, matplotlib, gdown; print('  torch', torch.__version__); print('  All packages OK')"

echo ""
echo "================================================"
echo "  Setup complete!"
echo ""
echo "  Next steps:"
echo "    source .venv/bin/activate"
echo "    python scripts/download_data.py"
echo "    python main.py --all"
echo "================================================"
