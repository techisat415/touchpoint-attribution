#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PYTHON="${PYTHON:-python3}"

"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Python 3.11 is required"'
"$PYTHON" -m src.data_download
"$PYTHON" src/sql_pipeline.py

for notebook in \
  notebooks/01_sessionization_eda.ipynb \
  notebooks/funnel.ipynb \
  notebooks/attribution.ipynb
do
  "$PYTHON" -m jupyter nbconvert \
    --to notebook \
    --execute \
    --inplace "$notebook" \
    --ExecutePreprocessor.timeout=3600
done

"$PYTHON" -m pytest -q
