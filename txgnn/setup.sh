#!/usr/bin/env bash
# One-time, idempotent setup. Everything is created inside this directory.
set -euo pipefail
cd "$(dirname "$0")"
export DGLBACKEND=pytorch
TXGNN_COMMIT=0e0203c3939f7d12da27aaf10e55daaff5424023
CKPT_GDRIVE_ID=1fxTFkjo2jvmz9k6vesDbCeucQjGRojLj

# 1. isolated Python 3.8 env (uv fetches an arm64 CPython if needed)
[ -d .venv ] || uv venv --python 3.8 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. official TxGNN source at a pinned commit (installed editable, deps come from requirements.txt)
[ -d vendor/TxGNN ] || git clone -q https://github.com/mims-harvard/TxGNN vendor/TxGNN
git -C vendor/TxGNN checkout -q "$TXGNN_COMMIT"
uv pip install --python .venv/bin/python -e vendor/TxGNN --no-deps

# 3. pretrained checkpoint (the TxGNN Explorer bundle, 1.6 GB zip; only 3 small files are kept)
if [ ! -f model_ckpt/model.pt ]; then
  mkdir -p model_ckpt
  [ -f model_ckpt/bundle.zip ] || .venv/bin/gdown "https://drive.google.com/uc?id=$CKPT_GDRIVE_ID" -O model_ckpt/bundle.zip
  unzip -q -o model_ckpt/bundle.zip 'TxGNNExplorer/model.pt' 'TxGNNExplorer/config.pkl' 'TxGNNExplorer/name_mapping.pkl' -d model_ckpt/raw
  mv model_ckpt/raw/TxGNNExplorer/* model_ckpt/ && rm -rf model_ckpt/raw model_ckpt/bundle.zip
fi

# 4. knowledge graph from Harvard Dataverse. Downloaded with curl to *.part and renamed only when complete,
#    because TxGNN's own downloader treats a truncated file as a valid local copy.
mkdir -p data
for pair in 7144484:kg.csv 7144482:node.csv 7144483:edges.csv; do
  id=${pair%%:*}; f=${pair##*:}
  [ -f "data/$f" ] && continue
  curl -fL --retry 20 --retry-all-errors --retry-delay 3 --speed-limit 50000 --speed-time 20 -C - -o "data/$f.part" "https://dataverse.harvard.edu/api/access/datafile/$id"
  mv "data/$f.part" "data/$f"
done

# 5. build + cache the processed graph/split (several minutes the first time)
.venv/bin/python -I -c "
from txgnn import TxData
TxData('./data').prepare_split(split='full_graph', seed=1)
print('setup complete')"
