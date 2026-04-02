import os
import pickle
import random
import re
import json
from collections import Counter
from functools import lru_cache

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


IMPRESSION_PATTERN = re.compile(r"IMPRESSION:(.*)", re.DOTALL | re.IGNORECASE)


class ArrayBackedTextEmbeddingCache:
    def __init__(self, root_path):
        self.root_path = root_path
        metadata_path = os.path.join(root_path, "metadata.json")
        if not os.path.exists(metadata_path):
            raise ValueError(f"Missing metadata.json in cache directory: {root_path}")
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.stay_ids = np.load(os.path.join(root_path, "stay_ids.npy"), mmap_mode="r")
        self.text_pre_emb = np.load(os.path.join(root_path, "text_pre_emb.npy"), mmap_mode="r")
        self.text_post_emb = np.load(os.path.join(root_path, "text_post_emb.npy"), mmap_mode="r")
        self.index_by_stay = {int(stay_id): idx for idx, stay_id in enumerate(self.stay_ids.tolist())}

    def __len__(self):
        return int(self.stay_ids.shape[0])

    def get(self, stay_id):
        idx = self.index_by_stay.get(int(stay_id))
        if idx is None:
            return None
        return {
            "text_pre_emb": self.text_pre_emb[idx],
            "text_post_emb": self.text_post_emb[idx],
        }


@lru_cache(maxsize=4)
def _load_data(data_path):
    with open(data_path, "rb") as f:
        # Tuple avoids accidental in-place edits while still sharing one cached object
        return tuple(pickle.load(f))


@lru_cache(maxsize=4)
def _load_text_embedding_cache(cache_path):
    if os.path.isdir(cache_path):
        cache = ArrayBackedTextEmbeddingCache(cache_path)
        metadata = dict(cache.metadata)
        metadata["data"] = cache
        return metadata
    with open(cache_path, "rb") as f:
        return pickle.load(f)


def normalize_model_identifier(model_name):
    if model_name and os.path.exists(model_name):
        return os.path.realpath(model_name)
    return model_name


def load_multimodal_records(data_path):
    return _load_data(data_path)


def load_text_embedding_cache(cache_path):
    return _load_text_embedding_cache(cache_path)


def get_text_embedding_cache_info(cache_path):
    cache = load_text_embedding_cache(cache_path)
    if not isinstance(cache, dict) or "data" not in cache:
        raise ValueError(f"Invalid text embedding cache format: {cache_path}")

    data = cache["data"]
    if not hasattr(data, "__len__"):
        raise ValueError(f"Invalid cache data payload: {cache_path}")

    embedding_dim = cache.get("embedding_dim")
    if embedding_dim is None and len(data) > 0:
        if isinstance(data, dict):
            first_entry = next(iter(data.values()))
        else:
            first_entry = data.get(int(cache.get("example_stay_id", 0))) if cache.get("example_stay_id") is not None else data.get(int(data.stay_ids[0]))
        embedding_dim = len(first_entry["text_pre_emb"])

    return {
        "model_name": cache.get("model_name"),
        "embedding_dim": int(embedding_dim) if embedding_dim is not None else None,
        "max_length": cache.get("max_length"),
        "text_template_version": cache.get("text_template_version"),
        "hidden_layer": cache.get("hidden_layer"),
        "storage_dtype": cache.get("storage_dtype"),
        "num_entries": len(data),
    }


def is_text_embedding_cache_compatible(cache_path, model_name=None, max_length=None):
    try:
        info = get_text_embedding_cache_info(cache_path)
    except Exception as exc:
        return False, f"failed to read cache metadata: {exc}"

    cached_model = normalize_model_identifier(info.get("model_name"))
    expected_model = normalize_model_identifier(model_name)
    if expected_model and cached_model and cached_model != expected_model:
        return (
            False,
            f"cache model mismatch: cache={cached_model}, expected={expected_model}",
        )

    cached_max_length = info.get("max_length")
    if max_length is not None and cached_max_length is not None and cached_max_length != max_length:
        return (
            False,
            f"cache max_length mismatch: cache={cached_max_length}, expected={max_length}",
        )

    return True, "compatible"


def _validate_split_ratios(val_ratio, test_ratio):
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")
    if not (0.0 <= test_ratio < 1.0):
        raise ValueError(f"test_ratio must be in [0, 1), got {test_ratio}")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError(
            f"val_ratio + test_ratio must be < 1, got {val_ratio + test_ratio:.4f}"
        )


def _normalize_split_by(split_by):
    split_by = split_by.lower()
    if split_by not in {"stay", "subject"}:
        raise ValueError(f"split_by must be one of stay/subject, got {split_by}")
    return split_by


def _build_grouped_indices(data, split_by):
    split_by = _normalize_split_by(split_by)
    groups = {}

    for idx, patient in enumerate(data):
        if split_by == "stay":
            group_id = int(patient["stay_id"])
        else:
            group_id = int(patient["subject_id"])

        group = groups.setdefault(
            group_id,
            {
                "indices": [],
                "labels": [],
                "subject_ids": set(),
                "stay_ids": set(),
            },
        )
        group["indices"].append(idx)
        group["labels"].append(int(patient["label"]))
        group["subject_ids"].add(int(patient["subject_id"]))
        group["stay_ids"].add(int(patient["stay_id"]))

    normalized_groups = {}
    for group_id, group in groups.items():
        normalized_groups[group_id] = {
            "indices": tuple(group["indices"]),
            "label": max(group["labels"]),
            "subject_ids": tuple(sorted(group["subject_ids"])),
            "stay_ids": tuple(sorted(group["stay_ids"])),
        }

    return normalized_groups


@lru_cache(maxsize=32)
def _build_split_indices(data_path, val_ratio, test_ratio, seed, split_by="subject"):
    _validate_split_ratios(val_ratio, test_ratio)
    split_by = _normalize_split_by(split_by)

    data = _load_data(data_path)
    grouped_indices = _build_grouped_indices(data, split_by)

    label_to_group_ids = {}
    for group_id, group in grouped_indices.items():
        label_to_group_ids.setdefault(group["label"], []).append(group_id)

    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for group_ids in label_to_group_ids.values():
        shuffled = list(group_ids)
        rng.shuffle(shuffled)

        total = len(shuffled)
        test_count = int(round(total * test_ratio))
        val_count = int(round(total * val_ratio))

        # Keep at least one training example per class whenever possible.
        max_non_train = max(0, total - 1)
        if test_count + val_count > max_non_train:
            overflow = test_count + val_count - max_non_train
            reduce_test = min(test_count, overflow)
            test_count -= reduce_test
            overflow -= reduce_test
            if overflow > 0:
                val_count = max(0, val_count - overflow)

        test_end = test_count
        val_end = test_end + val_count
        assigned_group_ids = {
            "test": shuffled[:test_end],
            "val": shuffled[test_end:val_end],
            "train": shuffled[val_end:],
        }

        for split_name, split_group_ids in assigned_group_ids.items():
            for group_id in split_group_ids:
                splits[split_name].extend(grouped_indices[group_id]["indices"])

    for split_name in splits:
        rng.shuffle(splits[split_name])
        splits[split_name] = tuple(splits[split_name])

    return splits


def get_split_summary(data_path, val_ratio=0.1, test_ratio=0.1, seed=42, split_by="subject"):
    data = _load_data(data_path)
    split_by = _normalize_split_by(split_by)
    splits = _build_split_indices(data_path, val_ratio, test_ratio, seed, split_by)
    summary = {}
    split_subject_ids = {}

    for split_name, indices in splits.items():
        labels = [int(data[idx]["label"]) for idx in indices]
        counts = Counter(labels)
        total = len(indices)
        positive = counts.get(1, 0)
        negative = counts.get(0, 0)
        subject_ids = {int(data[idx]["subject_id"]) for idx in indices}
        stay_ids = {int(data[idx]["stay_id"]) for idx in indices}
        split_subject_ids[split_name] = subject_ids
        summary[split_name] = {
            "size": total,
            "positive": positive,
            "negative": negative,
            "pos_rate": (positive / total) if total else 0.0,
            "unique_subjects": len(subject_ids),
            "unique_stays": len(stay_ids),
            "split_by": split_by,
        }

    summary["meta"] = {
        "split_by": split_by,
        "split_seed": seed,
        "subject_overlap": {
            "train_val": len(split_subject_ids["train"] & split_subject_ids["val"]),
            "train_test": len(split_subject_ids["train"] & split_subject_ids["test"]),
            "val_test": len(split_subject_ids["val"] & split_subject_ids["test"]),
        },
    }

    return summary


def clean_text(text):
    match = IMPRESSION_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    return text


def prepare_patient_texts(patient):
    static_info = (
        f"Age: {patient['static_features']['age']}, "
        f"Gender: {patient['static_features']['gender']}"
    )
    text_pre = static_info + " History: " + " ".join(
        clean_text(note["text"]) for note in patient["notes_pre"]
    )
    text_post = static_info + " Current: " + " ".join(
        clean_text(note["text"]) for note in patient["notes_post"]
    )
    return text_pre, text_post


class DistributedEvalSampler(Sampler):
    """Partition eval data across ranks without duplicating samples."""

    def __init__(self, dataset, num_replicas=1, rank=0):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self):
        dataset_len = len(self.dataset)
        if self.rank >= dataset_len:
            return 0
        return (dataset_len - self.rank + self.num_replicas - 1) // self.num_replicas


class MIMICDataset(Dataset):
    def __init__(
        self,
        data_path,
        mode="train",
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
        split_by="subject",
        text_embedding_cache_path=None,
        include_text=True,
        include_ts=True,
    ):
        if mode not in {"train", "val", "test"}:
            raise ValueError(f"mode must be one of train/val/test, got {mode}")

        self.data_path = data_path
        self.mode = mode
        self.split_seed = seed
        self.split_by = split_by
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.data = _load_data(data_path)
        self.indices = _build_split_indices(
            data_path,
            val_ratio,
            test_ratio,
            seed,
            split_by,
        )[mode]
        self.include_text = include_text
        self.include_ts = include_ts
        self.text_embedding_cache = None
        if text_embedding_cache_path is not None and include_text:
            self.text_embedding_cache = load_text_embedding_cache(text_embedding_cache_path)["data"]

    def __getitem__(self, idx):
        is_anchor = True
        graph_group_id = None
        if isinstance(idx, (tuple, list)):
            if len(idx) == 2:
                idx, is_anchor = idx
                graph_group_id = idx
            elif len(idx) == 3:
                idx, is_anchor, graph_group_id = idx
            else:
                raise ValueError(f"Unsupported sampler payload: {idx}")
        if graph_group_id is None:
            graph_group_id = idx

        patient = self.data[self.indices[idx]]
        stay_id = int(patient["stay_id"])
        subject_id = int(patient["subject_id"])

        if not self.include_text:
            text_pre = None
            text_post = None
        elif self.text_embedding_cache is not None:
            cached = self.text_embedding_cache.get(stay_id)
            if cached is None:
                raise KeyError(f"Missing text embedding cache entry for stay_id={stay_id}")
            text_pre = torch.tensor(cached["text_pre_emb"], dtype=torch.float32)
            text_post = torch.tensor(cached["text_post_emb"], dtype=torch.float32)
        else:
            text_pre, text_post = prepare_patient_texts(patient)

        if self.include_ts:
            ts_pre = torch.tensor(patient["ts_pre"], dtype=torch.float32)
            ts_post = torch.tensor(patient["ts_post"], dtype=torch.float32)
        else:
            ts_pre = None
            ts_post = None
        label = torch.tensor(patient["label"], dtype=torch.float32)

        return {
            "text_pre": text_pre,
            "text_post": text_post,
            "ts_pre": ts_pre,
            "ts_post": ts_post,
            "label": label,
            "id": stay_id,
            "subject_id": subject_id,
            "is_anchor": bool(is_anchor),
            "local_index": int(idx),
            "graph_group_id": int(graph_group_id),
        }

    def __len__(self):
        return len(self.indices)

def collate_fn(batch):
    if batch[0]['text_pre'] is None:
        text_pre = None
        text_post = None
    elif torch.is_tensor(batch[0]['text_pre']):
        text_pre = torch.stack([item['text_pre'] for item in batch])
        text_post = torch.stack([item['text_post'] for item in batch])
    else:
        text_pre = [item['text_pre'] for item in batch]
        text_post = [item['text_post'] for item in batch]
    if batch[0]['ts_pre'] is None:
        ts_pre = None
        ts_post = None
    else:
        ts_pre = torch.stack([item['ts_pre'] for item in batch])
        ts_post = torch.stack([item['ts_post'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    ids = [item['id'] for item in batch]
    subject_ids = [item['subject_id'] for item in batch]
    anchor_mask = torch.tensor([item.get('is_anchor', True) for item in batch], dtype=torch.bool)
    local_indices = [item.get('local_index') for item in batch]
    graph_group_ids = torch.tensor([item.get('graph_group_id', -1) for item in batch], dtype=torch.long)

    return {
        'text_pre': text_pre,
        'text_post': text_post,
        'ts_pre': ts_pre,
        'ts_post': ts_post,
        'labels': labels,
        'ids': ids,
        'subject_ids': subject_ids,
        'anchor_mask': anchor_mask,
        'local_indices': local_indices,
        'graph_group_ids': graph_group_ids,
    }
