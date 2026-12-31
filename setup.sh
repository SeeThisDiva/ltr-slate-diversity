#!/usr/bin/env bash
set -euo pipefail
echo "=== Initializing ltr-slate-diversity environment ==="
if [ ! -d ".git" ]; then git init; fi
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install polars pyarrow numpy scipy scikit-learn lightgbm rank-bm25 psutil pytest matplotlib streamlit pyyaml
echo "Setup complete. Run 'python -m ltr.cli download' to fetch MSLR-WEB10K Fold 1 and Amazon ESCI, then 'make reproduce'."
