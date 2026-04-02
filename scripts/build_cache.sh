#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p cache

LLM_MODEL="${LLM_MODEL:-$ROOT_DIR/models/Qwen2.5-3B}"
DATA_PATH="${DATA_PATH:-$ROOT_DIR/data/processed/multimodal_dataset.pkl}"
OUTPUT_PATH="${OUTPUT_PATH:-$ROOT_DIR/cache/text_embeddings.pkl}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_TEXT_LENGTH="${MAX_TEXT_LENGTH:-512}"

python build_text_embedding_cache.py \
  --data_path "$DATA_PATH" \
  --llm_model "$LLM_MODEL" \
  --output_path "$OUTPUT_PATH" \
  --batch_size "$BATCH_SIZE" \
  --max_text_length "$MAX_TEXT_LENGTH" \
  --llm_dtype auto
