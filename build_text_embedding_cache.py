import argparse
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from tmgl.data.dataset import (
    load_multimodal_records,
    normalize_model_identifier,
    prepare_patient_texts,
)


TEXT_TEMPLATE_VERSION = 1
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_DIR / "data" / "processed" / "multimodal_dataset.pkl"
DEFAULT_OUTPUT_PATH = PROJECT_DIR / "cache" / "text_embeddings.pkl"


def build_text_embedding_cache(
    data_path,
    llm_model,
    output_path,
    batch_size=64,
    max_text_length=512,
    llm_dtype="auto",
    hidden_layer=None,
    output_dtype="float32",
    max_records=None,
    force=False,
):
    if os.path.exists(output_path) and not force:
        print(f"Cache already exists at {output_path}; use --force to rebuild.")
        return

    from tmgl.models.llm_encoder import LLMEncoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Building text embedding cache on {device}...", flush=True)
    records = load_multimodal_records(data_path)
    if max_records is not None:
        records = records[:max_records]
    encoder = LLMEncoder(
        model_name=llm_model,
        freeze=True,
        device=device,
        max_length=max_text_length,
        model_dtype=llm_dtype,
        hidden_layer=hidden_layer,
    )

    np_dtype = np.float16 if output_dtype == "float16" else np.float32

    cache_data = {}
    total = len(records)
    start_time = time.time()

    for offset in range(0, total, batch_size):
        batch = records[offset:offset + batch_size]
        stay_ids = [int(item["stay_id"]) for item in batch]
        text_pairs = [prepare_patient_texts(item) for item in batch]
        text_pre_batch = [pair[0] for pair in text_pairs]
        text_post_batch = [pair[1] for pair in text_pairs]

        pre_embeddings = encoder(text_pre_batch).detach().cpu().numpy().astype(np_dtype, copy=False)
        post_embeddings = encoder(text_post_batch).detach().cpu().numpy().astype(np_dtype, copy=False)

        for stay_id, pre_embedding, post_embedding in zip(stay_ids, pre_embeddings, post_embeddings):
            cache_data[stay_id] = {
                "text_pre_emb": pre_embedding.copy(),
                "text_post_emb": post_embedding.copy(),
            }

        batch_index = offset // batch_size
        if batch_index % 10 == 0 or offset + batch_size >= total:
            elapsed = time.time() - start_time
            processed = min(offset + batch_size, total)
            print(
                f"Processed {processed}/{total} records "
                f"({processed / total:.1%}) in {elapsed / 60:.1f} min"
            , flush=True)

    payload = {
        "model_name": normalize_model_identifier(llm_model),
        "embedding_dim": int(encoder.hidden_size),
        "max_length": int(max_text_length),
        "text_template_version": TEXT_TEMPLATE_VERSION,
        "hidden_layer": None if hidden_layer is None else int(hidden_layer),
        "storage_dtype": output_dtype,
        "data": cache_data,
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    temp_path = output_path + ".tmp"
    with open(temp_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temp_path, output_path)

    print(f"Saved text embedding cache to {output_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path",
        type=str,
        default=str(DEFAULT_DATA_PATH),
    )
    parser.add_argument("--llm_model", type=str, required=True)
    parser.add_argument(
        "--output_path",
        type=str,
        default=str(DEFAULT_OUTPUT_PATH),
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_text_length", type=int, default=512)
    parser.add_argument("--llm_dtype", choices=["auto", "float16", "bfloat16"], default="auto")
    parser.add_argument("--hidden_layer", type=int, default=None)
    parser.add_argument("--output_dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--max_records", type=int, default=None)
    parser.add_argument(
        "--force",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    args = parser.parse_args()
    build_text_embedding_cache(
        data_path=args.data_path,
        llm_model=args.llm_model,
        output_path=args.output_path,
        batch_size=args.batch_size,
        max_text_length=args.max_text_length,
        llm_dtype=args.llm_dtype,
        hidden_layer=args.hidden_layer,
        output_dtype=args.output_dtype,
        max_records=args.max_records,
        force=args.force,
    )
