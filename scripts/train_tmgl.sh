#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p outputs/checkpoints

LLM_MODEL="${LLM_MODEL:-$ROOT_DIR/models/Qwen2.5-3B}"
DATA_PATH="${DATA_PATH:-$ROOT_DIR/data/processed/multimodal_dataset.pkl}"
TEXT_EMBED_CACHE="${TEXT_EMBED_CACHE:-$ROOT_DIR/cache/text_embeddings.pkl}"
SAVE_DIR="${SAVE_DIR:-$ROOT_DIR/outputs/checkpoints}"
NUM_GPUS="${NUM_GPUS:-1}"

COMMON_ARGS=(
  --data_path "$DATA_PATH"
  --llm_model "$LLM_MODEL"
  --save_dir "$SAVE_DIR"
  --split_by subject
  --monitor_metric pr_auc
  --batch_size 32
  --epochs 20
  --k 5
  --cross_modal_mode cross_attn
  --temporal_mode concat
  --classifier_mode gnn
  --graph_views text,ts,global
  --graph_layer_type gcn
  --ts_encoder_type lstm
  --ts_bidirectional
  --text_embedding_cache_path "$TEXT_EMBED_CACHE"
  --use_text_embedding_cache
  --amp
  --tf32
)

if [ "$NUM_GPUS" -gt 1 ]; then
  torchrun --standalone --nproc_per_node="$NUM_GPUS" train.py "${COMMON_ARGS[@]}"
else
  python train.py "${COMMON_ARGS[@]}"
fi
