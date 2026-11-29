#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

DATA=${1:-$HOME/ai_course/hw4}
OUT=${2:-$HOME/ai_course/hw4_colab}
[ -f splits/hw4.csv ] || { echo "no splits/hw4.csv, run scripts/split.py first"; exit 1; }
mkdir -p "$OUT/data"

rm -f "$OUT/hw4_code.zip"
zip -q -r "$OUT/hw4_code.zip" hw4 scripts splits pyproject.toml -x "*__pycache__*"
for f in train.csv test.csv sample_submission.csv; do
    cp -u "$DATA/$f" "$OUT/data/"
done
du -sh "$OUT"/*
echo "upload the folder $OUT to Google Drive as MyDrive/hw4_colab, then open notebooks/colab.ipynb in Colab"
