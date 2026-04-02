import math
import os
import pickle
import random

import numpy as np
import torch
from torch.utils.data import Sampler


class ApproxGlobalNeighborIndex:
    """Approximate global neighbor index for batch-local subgraph training.

    The main issue with the previous graph branch is that graphs were constructed inside
    random mini-batches. This index builds a deterministic coarse nearest-neighbor map
    over each split so every anchor sample can pull in globally similar context nodes.
    """

    def __init__(
        self,
        dataset,
        num_neighbors=8,
        num_projections=4,
        candidate_window=24,
        text_dims_per_segment=12,
        seed=42,
    ):
        self.dataset = dataset
        self.num_neighbors = int(num_neighbors)
        self.num_projections = int(num_projections)
        self.candidate_window = int(candidate_window)
        self.text_dims_per_segment = int(text_dims_per_segment)
        self.seed = int(seed)
        self.neighbors = self._load_or_build()

    def _cache_path(self):
        data_dir = os.path.dirname(os.path.abspath(self.dataset.data_path))
        cache_dir = os.path.join(data_dir, '.graph_neighbor_cache')
        os.makedirs(cache_dir, exist_ok=True)
        cache_name = (
            f"neighbors_{self.dataset.mode}_splitby-{self.dataset.split_by}"
            f"_splitseed-{self.dataset.split_seed}_n-{len(self.dataset.indices)}"
            f"_k-{self.num_neighbors}_p-{self.num_projections}_w-{self.candidate_window}"
            f"_td-{self.text_dims_per_segment}_text-{int(bool(getattr(self.dataset, 'text_embedding_cache', None)))}"
            f"_ts-{int(bool(getattr(self.dataset, 'include_ts', False)))}.pkl"
        )
        return os.path.join(cache_dir, cache_name)

    @staticmethod
    def _normalize_rows(matrix):
        norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-6
        return matrix / norms

    def _text_indices(self, text_dim):
        take = min(self.text_dims_per_segment, text_dim)
        rng = np.random.default_rng(self.seed)
        return (
            rng.choice(text_dim, size=take, replace=False),
            rng.choice(text_dim, size=take, replace=False),
            rng.choice(text_dim, size=take, replace=False),
        )

    def _build_feature_matrix(self):
        parts = []
        text_cache = getattr(self.dataset, 'text_embedding_cache', None)
        text_indices = None
        if text_cache:
            first_item = next(iter(text_cache.values()), None)
            if first_item is not None:
                text_dim = len(first_item['text_pre_emb'])
                text_indices = self._text_indices(text_dim)

        for local_idx in range(len(self.dataset)):
            patient = self.dataset.data[self.dataset.indices[local_idx]]
            row_parts = []

            if text_indices is not None:
                cached = text_cache[int(patient['stay_id'])]
                pre = np.asarray(cached['text_pre_emb'], dtype=np.float32)
                post = np.asarray(cached['text_post_emb'], dtype=np.float32)
                delta = post - pre
                idx_pre, idx_post, idx_delta = text_indices
                row_parts.extend(
                    [
                        pre[idx_pre],
                        post[idx_post],
                        delta[idx_delta],
                    ]
                )

            if getattr(self.dataset, 'include_ts', False):
                ts_pre = np.asarray(patient['ts_pre'], dtype=np.float32)
                ts_post = np.asarray(patient['ts_post'], dtype=np.float32)
                pre_mean = ts_pre.mean(axis=0)
                post_mean = ts_post.mean(axis=0)
                delta = post_mean - pre_mean
                row_parts.extend([pre_mean, post_mean, delta])

            if not row_parts:
                row_parts.append(np.array([float(patient['label'])], dtype=np.float32))

            features = np.concatenate(row_parts, axis=0).astype(np.float32)
            parts.append(features)

        matrix = np.stack(parts, axis=0)
        return self._normalize_rows(matrix)

    def _build_neighbors(self, features):
        num_samples = features.shape[0]
        if num_samples <= 1:
            return [tuple() for _ in range(num_samples)]

        candidate_sets = [set() for _ in range(num_samples)]
        rng = np.random.default_rng(self.seed + 97)
        projections = rng.standard_normal((self.num_projections, features.shape[1])).astype(np.float32)

        for projection in projections:
            scores = features @ projection
            order = np.argsort(scores)
            positions = np.empty(num_samples, dtype=np.int64)
            positions[order] = np.arange(num_samples, dtype=np.int64)

            for sample_idx in range(num_samples):
                center = int(positions[sample_idx])
                start = max(0, center - self.candidate_window)
                end = min(num_samples, center + self.candidate_window + 1)
                candidate_sets[sample_idx].update(order[start:end].tolist())

        neighbors = []
        for sample_idx, candidate_set in enumerate(candidate_sets):
            candidate_set.discard(sample_idx)
            if not candidate_set:
                neighbors.append(tuple())
                continue

            candidate_idx = np.fromiter(candidate_set, dtype=np.int64)
            sims = features[candidate_idx] @ features[sample_idx]
            ranked = np.argsort(-sims)
            selected = []
            for rank_idx in ranked:
                if sims[rank_idx] <= 0.0:
                    continue
                selected.append(int(candidate_idx[rank_idx]))
                if len(selected) >= self.num_neighbors:
                    break
            neighbors.append(tuple(selected))
        return neighbors

    def _load_or_build(self):
        cache_path = self._cache_path()
        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                payload = pickle.load(f)
            return payload['neighbors']

        features = self._build_feature_matrix()
        neighbors = self._build_neighbors(features)
        with open(cache_path, 'wb') as f:
            pickle.dump(
                {
                    'neighbors': neighbors,
                    'num_samples': len(self.dataset),
                    'num_neighbors': self.num_neighbors,
                    'num_projections': self.num_projections,
                    'candidate_window': self.candidate_window,
                    'text_dims_per_segment': self.text_dims_per_segment,
                },
                f,
            )
        return neighbors


class ExactGlobalNeighborIndex(ApproxGlobalNeighborIndex):
    """Exact top-k global neighbor index built from split-level coarse features."""

    def __init__(
        self,
        dataset,
        num_neighbors=8,
        num_projections=4,
        candidate_window=24,
        text_dims_per_segment=12,
        seed=42,
        build_device="auto",
        query_chunk_size=1024,
    ):
        self.build_device = build_device
        self.query_chunk_size = int(query_chunk_size)
        super().__init__(
            dataset=dataset,
            num_neighbors=num_neighbors,
            num_projections=num_projections,
            candidate_window=candidate_window,
            text_dims_per_segment=text_dims_per_segment,
            seed=seed,
        )

    def _cache_path(self):
        data_dir = os.path.dirname(os.path.abspath(self.dataset.data_path))
        cache_dir = os.path.join(data_dir, '.graph_neighbor_cache')
        os.makedirs(cache_dir, exist_ok=True)
        cache_name = (
            f"neighbors_exact_{self.dataset.mode}_splitby-{self.dataset.split_by}"
            f"_splitseed-{self.dataset.split_seed}_n-{len(self.dataset.indices)}"
            f"_k-{self.num_neighbors}_td-{self.text_dims_per_segment}"
            f"_chunk-{self.query_chunk_size}"
            f"_text-{int(bool(getattr(self.dataset, 'text_embedding_cache', None)))}"
            f"_ts-{int(bool(getattr(self.dataset, 'include_ts', False)))}.pkl"
        )
        return os.path.join(cache_dir, cache_name)

    def _resolve_device(self):
        if self.build_device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.build_device

    def _build_neighbors(self, features):
        num_samples = features.shape[0]
        if num_samples <= 1:
            return [tuple() for _ in range(num_samples)]

        device = self._resolve_device()
        dtype = torch.float16 if device == "cuda" else torch.float32
        feature_tensor = torch.as_tensor(features, dtype=dtype, device=device)
        max_neighbors = min(self.num_neighbors, num_samples - 1)
        neighbors = []

        for start in range(0, num_samples, self.query_chunk_size):
            end = min(start + self.query_chunk_size, num_samples)
            query = feature_tensor[start:end]
            sims = query @ feature_tensor.t()
            row_idx = torch.arange(end - start, device=device)
            col_idx = torch.arange(start, end, device=device)
            sims[row_idx, col_idx] = -1.0

            values, indices = torch.topk(sims, k=max_neighbors, dim=1)
            values = values.float().cpu().numpy()
            indices = indices.cpu().numpy()
            for row_vals, row_idx in zip(values, indices):
                selected = []
                for value, idx in zip(row_vals.tolist(), row_idx.tolist()):
                    if value <= 0.0:
                        continue
                    selected.append(int(idx))
                neighbors.append(tuple(selected))

        return neighbors


class GraphSubgraphBatchSampler(Sampler):
    """Yield anchor samples plus retrieved global context neighbors."""

    def __init__(
        self,
        dataset,
        neighbor_index,
        batch_size,
        anchor_ratio=0.625,
        shuffle=True,
        seed=42,
        num_replicas=1,
        rank=0,
        drop_last=False,
    ):
        self.dataset = dataset
        self.neighbor_index = neighbor_index
        self.batch_size = int(batch_size)
        self.anchor_ratio = float(anchor_ratio)
        self.shuffle = shuffle
        self.seed = int(seed)
        self.num_replicas = int(max(num_replicas, 1))
        self.rank = int(rank)
        self.drop_last = bool(drop_last)
        self.epoch = 0

        if self.batch_size <= 0:
            raise ValueError(f'batch_size must be positive, got {batch_size}')
        if not (0.0 < self.anchor_ratio <= 1.0):
            raise ValueError(f'anchor_ratio must be in (0, 1], got {anchor_ratio}')
        if not (0 <= self.rank < self.num_replicas):
            raise ValueError(
                f'rank must be in [0, {self.num_replicas}), got {self.rank}'
            )

        self.anchor_batch_size = max(1, int(round(self.batch_size * self.anchor_ratio)))
        self.num_anchor_batches = math.ceil((len(self.dataset) - self.rank) / self.num_replicas / self.anchor_batch_size) if len(self.dataset) > self.rank else 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _rank_anchor_order(self):
        order = list(range(len(self.dataset)))
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(order)
        return order[self.rank :: self.num_replicas]

    def __iter__(self):
        anchors = self._rank_anchor_order()
        for start in range(0, len(anchors), self.anchor_batch_size):
            anchor_batch = anchors[start : start + self.anchor_batch_size]
            batch = [(anchor_idx, True, anchor_idx) for anchor_idx in anchor_batch]
            seen = set(anchor_batch)
            neighbor_iters = [iter(self.neighbor_index.neighbors[idx]) for idx in anchor_batch]

            made_progress = True
            while len(batch) < self.batch_size and made_progress:
                made_progress = False
                for anchor_idx, neighbor_iter in zip(anchor_batch, neighbor_iters):
                    try:
                        neighbor_idx = next(neighbor_iter)
                    except StopIteration:
                        continue
                    if neighbor_idx in seen:
                        continue
                    batch.append((neighbor_idx, False, anchor_idx))
                    seen.add(neighbor_idx)
                    made_progress = True
                    if len(batch) >= self.batch_size:
                        break

            if self.drop_last and len(batch) < self.anchor_batch_size:
                continue
            yield batch

    def __len__(self):
        return self.num_anchor_batches
