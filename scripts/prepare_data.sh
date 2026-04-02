#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p data/processed

python -m tmgl.data.extract_cohort
mv -f cohort_data.csv data/processed/cohort_data.csv

python -m tmgl.data.extract_text_features
mv -f text_features.csv data/processed/text_features.csv

python -m tmgl.data.extract_ts_features
mv -f ts_features.pkl data/processed/ts_features.pkl
if [ -f ts_feature_spec.json ]; then
  mv -f ts_feature_spec.json data/processed/ts_feature_spec.json
fi

python -m tmgl.data.merge_data \
  || python tmgl/data/merge_data.py

mv -f multimodal_dataset.pkl data/processed/multimodal_dataset.pkl
