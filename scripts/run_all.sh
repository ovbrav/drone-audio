#!/usr/bin/env bash
# Full pipeline, end to end (built for the Mac Studio; works on any machine).
#   bash scripts/run_all.sh                 # prepare data, train, evaluate, build demo
#   EPOCHS=5 SEEDS="0" bash scripts/run_all.sh   # quick run
set -euo pipefail
cd "$(dirname "$0")/.."
EPOCHS=${EPOCHS:-25}
SEEDS=${SEEDS:-"0 1 2"}
ITU_ZIP=${ITU_ZIP:-$HOME/Downloads/itu-aris-lab-acoustic-drone-dataset-v1.1.0.zip}

if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install -q -e '.[dev]'

mkdir -p data/raw
[ -d data/raw/ESC-50 ] || git clone --depth 1 https://github.com/karolpiczak/ESC-50 data/raw/ESC-50
if [ ! -d data/raw/itu ]; then
  echo "unzipping $ITU_ZIP (download: https://doi.org/10.5281/zenodo.22682338)"
  mkdir -p data/raw/itu && unzip -q "$ITU_ZIP" -d data/raw/itu
fi
[ -f data/cache/itu.npz ] || python scripts/prepare_data.py --esc50 data/raw/ESC-50 --itu data/raw/itu

for s in $SEEDS; do
  out=$([ "$s" = 0 ] && echo models/v1 || echo runs/seed$s)
  name=$([ "$s" = 0 ] && echo v1 || echo seed$s)
  python scripts/train.py --epochs "$EPOCHS" --seed "$s" --out "$out" 2>&1 | tee "logs-train-$name.txt"
  python scripts/evaluate.py --run "$out" --name "$name"
done
python scripts/train.py --epochs "$EPOCHS" --split-col split_temporal --out runs/temporal 2>&1 | tee logs-train-temporal.txt
python scripts/evaluate.py --run runs/temporal --name temporal
python scripts/baseline.py
python scripts/summarize.py

python scripts/make_examples.py
python scripts/build_web.py --run models/v1
python -m pytest -q
echo "done: see results/SUMMARY.md"
