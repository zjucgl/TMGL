import argparse
import json
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from tmgl.data.dataset import (
    DistributedEvalSampler,
    MIMICDataset,
    collate_fn,
    get_split_summary,
    get_text_embedding_cache_info,
    is_text_embedding_cache_compatible,
)
from tmgl.utils.graph_batching import ApproxGlobalNeighborIndex, ExactGlobalNeighborIndex, GraphSubgraphBatchSampler
from tmgl.utils.loss import FocalLoss


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_DIR / "data" / "processed" / "multimodal_dataset.pkl"
DEFAULT_MODEL_PATH = PROJECT_DIR / "models" / "Qwen2.5-3B"
DEFAULT_CHECKPOINT_DIR = PROJECT_DIR / "outputs" / "checkpoints"
DEFAULT_TEXT_CACHE_PATH = PROJECT_DIR / "cache" / "text_embeddings.pkl"


MONITOR_METRICS = {"loss", "auc", "pr_auc", "f1", "best_f1", "precision", "recall"}


def compute_binary_classification_metrics(y_true, y_score, threshold=0.5):
    y_true = y_true.float().view(-1)
    y_score = y_score.float().view(-1)

    y_pred = (y_score >= threshold).float()
    tp = int(torch.sum((y_pred == 1) & (y_true == 1)).item())
    fp = int(torch.sum((y_pred == 1) & (y_true == 0)).item())
    tn = int(torch.sum((y_pred == 0) & (y_true == 0)).item())
    fn = int(torch.sum((y_pred == 0) & (y_true == 1)).item())

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def compute_auc_pr_auc_f1(y_true, y_score, threshold=0.5):
    y_true = y_true.float().view(-1)
    y_score = y_score.float().view(-1)

    pos_count = torch.sum(y_true == 1).item()
    neg_count = torch.sum(y_true == 0).item()

    if pos_count == 0 or neg_count == 0:
        auc = float("nan")
        pr_auc = float("nan")
    else:
        order = torch.argsort(y_score, descending=True)
        y_sorted = y_true[order]
        tp = torch.cumsum(y_sorted, dim=0)
        fp = torch.cumsum(1 - y_sorted, dim=0)

        zero = y_score.new_tensor([0.0])
        one = y_score.new_tensor([1.0])
        tpr = torch.cat([zero, tp / pos_count])
        fpr = torch.cat([zero, fp / neg_count])
        auc = torch.trapz(tpr, fpr).item()

        precision = tp / (tp + fp + 1e-12)
        recall = tp / pos_count
        precision = torch.cat([one, precision])
        recall = torch.cat([zero, recall])
        pr_auc = torch.trapz(precision, recall).item()

    cls_metrics = compute_binary_classification_metrics(y_true, y_score, threshold=threshold)
    return auc, pr_auc, cls_metrics["f1"]


def find_best_f1_threshold(y_true, y_score, min_threshold=0.01, max_threshold=0.99, steps=99):
    if steps <= 1:
        _, _, f1 = compute_auc_pr_auc_f1(y_true, y_score, threshold=0.5)
        return 0.5, f1

    thresholds = torch.linspace(min_threshold, max_threshold, steps=steps)
    best_threshold = float(thresholds[0].item())
    best_f1 = -1.0

    for threshold in thresholds.tolist():
        _, _, f1 = compute_auc_pr_auc_f1(y_true, y_score, threshold=threshold)
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_threshold = float(threshold)

    return best_threshold, best_f1


def init_distributed(args):
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False, 0, 1, 0

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    backend = args.ddp_backend
    if backend == "auto":
        backend = "nccl" if torch.cuda.is_available() else "gloo"

    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    return True, rank, world_size, local_rank


def cleanup_distributed(is_distributed):
    if is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def all_gather_tensor_cpu(tensor, world_size, is_distributed):
    if not is_distributed or world_size == 1:
        return tensor

    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, tensor)
    return torch.cat(gathered, dim=0)


def save_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def resolve_amp_dtype(amp_dtype):
    if amp_dtype == "float16":
        return torch.float16
    if amp_dtype == "bfloat16":
        return torch.bfloat16
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def create_grad_scaler(enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def maybe_autocast(device, enabled, amp_dtype):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


def seed_everything(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_worker_init_fn(base_seed, rank):
    def _seed_worker(worker_id):
        worker_seed = base_seed + rank * 1000 + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _seed_worker


def configure_runtime(args):
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(args.matmul_precision)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
        torch.backends.cudnn.allow_tf32 = args.tf32
        if not args.deterministic:
            torch.backends.cudnn.benchmark = args.cudnn_benchmark


def build_dataloader(
    dataset,
    batch_size,
    shuffle,
    sampler,
    args,
    use_pin_memory,
    rank,
    loader_offset,
    batch_sampler=None,
):
    loader_kwargs = {
        "dataset": dataset,
        "collate_fn": collate_fn,
        "num_workers": args.num_workers,
        "pin_memory": use_pin_memory,
        "worker_init_fn": make_worker_init_fn(args.seed + loader_offset, rank),
    }

    generator = torch.Generator()
    generator.manual_seed(args.seed + loader_offset)
    loader_kwargs["generator"] = generator

    if batch_sampler is not None:
        loader_kwargs["batch_sampler"] = batch_sampler
    else:
        loader_kwargs["batch_size"] = batch_size
        loader_kwargs["shuffle"] = shuffle
        loader_kwargs["sampler"] = sampler

    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = args.persistent_workers
        if args.prefetch_factor is not None and args.prefetch_factor > 0:
            loader_kwargs["prefetch_factor"] = args.prefetch_factor

    return DataLoader(**loader_kwargs)


def maybe_move_text_batch(text_pre, text_post, device, non_blocking):
    if torch.is_tensor(text_pre):
        text_pre = text_pre.to(device, non_blocking=non_blocking)
        text_post = text_post.to(device, non_blocking=non_blocking)
    return text_pre, text_post


def maybe_move_ts_batch(ts_pre, ts_post, device, non_blocking):
    if torch.is_tensor(ts_pre):
        ts_pre = ts_pre.to(device, non_blocking=non_blocking)
        ts_post = ts_post.to(device, non_blocking=non_blocking)
    return ts_pre, ts_post


def evaluate(
    model,
    data_loader,
    criterion,
    device,
    world_size,
    is_distributed,
    threshold,
    threshold_search_steps,
    threshold_min,
    threshold_max,
    amp_enabled,
    amp_dtype,
    non_blocking,
    max_batches=None,
):
    model.eval()
    total_loss = torch.tensor(0.0, device=device)
    total_count = torch.tensor(0.0, device=device)
    all_probs = []
    all_labels = []
    all_gate_values = []

    with torch.inference_mode():
        for step, batch in enumerate(data_loader):
            text_pre = batch["text_pre"]
            text_post = batch["text_post"]
            text_pre, text_post = maybe_move_text_batch(
                text_pre, text_post, device, non_blocking
            )
            ts_pre, ts_post = maybe_move_ts_batch(
                batch["ts_pre"], batch["ts_post"], device, non_blocking
            )
            labels = batch["labels"].to(device, non_blocking=non_blocking).unsqueeze(1)
            anchor_mask = batch.get("anchor_mask")
            if anchor_mask is None:
                anchor_mask = torch.ones(labels.size(0), dtype=torch.bool, device=device)
            else:
                anchor_mask = anchor_mask.to(device=device, non_blocking=non_blocking)

            with maybe_autocast(device, amp_enabled, amp_dtype):
                probs, aux_weights = model(
                    text_pre,
                    text_post,
                    ts_pre,
                    ts_post,
                    graph_group_ids=batch.get("graph_group_ids"),
                    anchor_mask=anchor_mask,
                )
                probs_anchor = probs[anchor_mask]
                labels_anchor = labels[anchor_mask]
                loss = criterion(probs_anchor, labels_anchor)

            batch_size_curr = labels_anchor.size(0)
            total_loss += loss.detach() * batch_size_curr
            total_count += batch_size_curr
            all_probs.append(probs_anchor.detach().view(-1).float().cpu())
            all_labels.append(labels_anchor.detach().view(-1).float().cpu())
            gate_values = aux_weights.get("prediction_gate") if isinstance(aux_weights, dict) else None
            if gate_values is not None:
                all_gate_values.append(gate_values[anchor_mask].detach().view(-1).float().cpu())

            if max_batches is not None and (step + 1) >= max_batches:
                break

    if is_distributed:
        dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_count, op=dist.ReduceOp.SUM)

    avg_loss = (total_loss / torch.clamp(total_count, min=1.0)).item()
    all_probs = torch.cat(all_probs) if all_probs else torch.empty(0, dtype=torch.float32)
    all_labels = torch.cat(all_labels) if all_labels else torch.empty(0, dtype=torch.float32)
    all_probs = all_gather_tensor_cpu(all_probs, world_size, is_distributed)
    all_labels = all_gather_tensor_cpu(all_labels, world_size, is_distributed)
    all_gate_values = torch.cat(all_gate_values) if all_gate_values else torch.empty(0, dtype=torch.float32)
    all_gate_values = all_gather_tensor_cpu(all_gate_values, world_size, is_distributed)

    auc, pr_auc, f1 = compute_auc_pr_auc_f1(all_labels, all_probs, threshold=threshold)
    cls_metrics = compute_binary_classification_metrics(all_labels, all_probs, threshold=threshold)
    best_threshold, best_f1 = find_best_f1_threshold(
        all_labels,
        all_probs,
        min_threshold=threshold_min,
        max_threshold=threshold_max,
        steps=threshold_search_steps,
    )

    return {
        "loss": avg_loss,
        "auc": auc,
        "pr_auc": pr_auc,
        "f1": f1,
        "precision": cls_metrics["precision"],
        "recall": cls_metrics["recall"],
        "confusion_matrix": cls_metrics["confusion_matrix"],
        "threshold": threshold,
        "best_threshold": best_threshold,
        "best_f1": best_f1,
        "num_samples": int(all_labels.numel()),
        "prediction_gate_mean": float(all_gate_values.mean().item()) if all_gate_values.numel() > 0 else None,
    }


def get_metric_value(metrics, metric_name):
    if metric_name not in MONITOR_METRICS:
        raise ValueError(f"Unsupported monitor metric: {metric_name}")
    return metrics[metric_name]


def is_higher_better(metric_name):
    return metric_name != "loss"


def initialize_best_metric(metric_name):
    return -float("inf") if is_higher_better(metric_name) else float("inf")


def is_better_metric(current_value, best_value, metric_name, min_delta):
    if math.isnan(current_value):
        return False
    if is_higher_better(metric_name):
        return current_value > best_value + min_delta
    return current_value < best_value - min_delta


def parse_graph_views(graph_views):
    views = tuple(view.strip() for view in graph_views.split(",") if view.strip())
    if not views:
        raise ValueError("graph_views cannot be empty")
    return views


def train(args):
    from tmgl.models.predictor import MIMICQuantificationModel

    is_distributed, rank, world_size, local_rank = init_distributed(args)
    seed_everything(args.seed, deterministic=args.deterministic)
    configure_runtime(args)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}" if is_distributed else "cuda")
    else:
        device = torch.device("cpu")

    is_main = rank == 0
    graph_views = parse_graph_views(args.graph_views)
    amp_enabled = args.amp and device.type == "cuda"
    amp_dtype = resolve_amp_dtype(args.amp_dtype)
    non_blocking = args.pin_memory and device.type == "cuda"
    use_text_embedding_cache = args.use_text_embedding_cache and args.freeze_llm and args.use_text_modal
    text_embedding_cache_path = None
    text_embedding_cache_info = None

    if use_text_embedding_cache:
        if not args.text_embedding_cache_path:
            if is_main:
                print("Text embedding cache requested but no cache path was provided. Falling back to online text encoding.")
            use_text_embedding_cache = False
        elif not os.path.exists(args.text_embedding_cache_path):
            if is_main:
                print(
                    f"Text embedding cache not found at {args.text_embedding_cache_path}. "
                    "Falling back to online text encoding."
                )
            use_text_embedding_cache = False
        else:
            cache_ok, cache_msg = is_text_embedding_cache_compatible(
                args.text_embedding_cache_path,
                model_name=args.llm_model,
                max_length=args.max_text_length,
            )
            if cache_ok:
                text_embedding_cache_path = args.text_embedding_cache_path
                text_embedding_cache_info = get_text_embedding_cache_info(text_embedding_cache_path)
            else:
                if is_main:
                    print(
                        f"Text embedding cache disabled because it is incompatible: {cache_msg}. "
                        "Falling back to online text encoding."
                    )
                use_text_embedding_cache = False

    if use_text_embedding_cache and amp_enabled:
        if is_main:
            print(
                "AMP has been disabled for cached text embeddings because mixed precision "
                "caused unstable training in this configuration."
            )
        amp_enabled = False

    if is_main:
        os.makedirs(args.save_dir, exist_ok=True)

    split_summary = get_split_summary(
        args.data_path,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.split_seed,
        split_by=args.split_by,
    )

    if is_main:
        print(f"Using device: {device}")
        if is_distributed:
            print(
                f"Distributed training enabled: world_size={world_size}, "
                f"backend={dist.get_backend()}"
            )
        print(
            f"Runtime config | amp={amp_enabled} ({amp_dtype}) | tf32={args.tf32} | "
            f"num_workers={args.num_workers} | max_text_length={args.max_text_length} | "
            f"split_by={args.split_by} | seed={args.seed} | monitor_metric={args.monitor_metric}"
        )
        print(
            f"Model config | text={args.use_text_modal} | ts={args.use_ts_modal} | "
            f"cross_modal={args.cross_modal_mode} | temporal={args.temporal_mode} | "
            f"classifier={args.classifier_mode} | ts_encoder={args.ts_encoder_type} | graph_views={graph_views} | graph_view_features={args.graph_view_feature_mode} | graph_prediction={args.graph_prediction_mode}"
        )
        if use_text_embedding_cache:
            print(
                f"Text embedding cache enabled: {text_embedding_cache_path} | "
                f"embedding_dim={text_embedding_cache_info['embedding_dim']}"
            )
        else:
            print("Text embedding cache disabled; text embeddings will be computed online.")
        for split_name in ("train", "val", "test"):
            stats = split_summary[split_name]
            print(
                f"Split {split_name}: size={stats['size']} | positive={stats['positive']} | "
                f"negative={stats['negative']} | pos_rate={stats['pos_rate']:.4f} | "
                f"unique_subjects={stats['unique_subjects']}"
            )
        overlap = split_summary["meta"]["subject_overlap"]
        print(
            f"Subject overlap | train-val={overlap['train_val']} | "
            f"train-test={overlap['train_test']} | val-test={overlap['val_test']}"
        )
        save_json(os.path.join(args.save_dir, "split_summary.json"), split_summary)
        save_json(os.path.join(args.save_dir, "experiment_config.json"), vars(args))

    if is_main:
        print("Loading data...")
    train_dataset = MIMICDataset(
        args.data_path,
        mode="train",
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.split_seed,
        split_by=args.split_by,
        text_embedding_cache_path=text_embedding_cache_path,
        include_text=args.use_text_modal,
        include_ts=args.use_ts_modal,
    )
    val_dataset = MIMICDataset(
        args.data_path,
        mode="val",
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.split_seed,
        split_by=args.split_by,
        text_embedding_cache_path=text_embedding_cache_path,
        include_text=args.use_text_modal,
        include_ts=args.use_ts_modal,
    )
    test_dataset = MIMICDataset(
        args.data_path,
        mode="test",
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.split_seed,
        split_by=args.split_by,
        text_embedding_cache_path=text_embedding_cache_path,
        include_text=args.use_text_modal,
        include_ts=args.use_ts_modal,
    )

    graph_batching_enabled = args.graph_coherent_batches and args.classifier_mode == "gnn"

    if graph_batching_enabled:
        index_cls = ExactGlobalNeighborIndex if args.graph_neighbor_index_mode == "exact" else ApproxGlobalNeighborIndex
        index_kwargs = dict(
            num_neighbors=args.graph_context_neighbors,
            num_projections=args.graph_projection_count,
            candidate_window=args.graph_candidate_window,
            text_dims_per_segment=args.graph_text_signature_dims,
        )
        if args.graph_neighbor_index_mode == "exact":
            index_kwargs.update(
                build_device=args.graph_exact_build_device,
                query_chunk_size=args.graph_exact_query_chunk_size,
            )
        if is_main:
            print(f"Building {args.graph_neighbor_index_mode} global neighbor indices for subgraph batches...")
        train_neighbor_index = index_cls(
            train_dataset,
            seed=args.split_seed,
            **index_kwargs,
        )
        val_neighbor_index = index_cls(
            val_dataset,
            seed=args.split_seed + 1000,
            **index_kwargs,
        )
        test_neighbor_index = index_cls(
            test_dataset,
            seed=args.split_seed + 2000,
            **index_kwargs,
        )

        train_sampler = GraphSubgraphBatchSampler(
            train_dataset,
            neighbor_index=train_neighbor_index,
            batch_size=args.batch_size,
            anchor_ratio=args.graph_anchor_ratio,
            shuffle=True,
            seed=args.seed,
            num_replicas=world_size if is_distributed else 1,
            rank=rank,
        )
        val_sampler = GraphSubgraphBatchSampler(
            val_dataset,
            neighbor_index=val_neighbor_index,
            batch_size=args.batch_size,
            anchor_ratio=args.graph_anchor_ratio,
            shuffle=False,
            seed=args.seed + 1000,
            num_replicas=world_size if is_distributed else 1,
            rank=rank,
        )
        test_sampler = GraphSubgraphBatchSampler(
            test_dataset,
            neighbor_index=test_neighbor_index,
            batch_size=args.batch_size,
            anchor_ratio=args.graph_anchor_ratio,
            shuffle=False,
            seed=args.seed + 2000,
            num_replicas=world_size if is_distributed else 1,
            rank=rank,
        )
    else:
        train_sampler = (
            DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
            if is_distributed
            else None
        )
        val_sampler = (
            DistributedEvalSampler(val_dataset, num_replicas=world_size, rank=rank)
            if is_distributed
            else None
        )
        test_sampler = (
            DistributedEvalSampler(test_dataset, num_replicas=world_size, rank=rank)
            if is_distributed
            else None
        )

    use_pin_memory = args.pin_memory and device.type == "cuda"
    train_loader = build_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=None if graph_batching_enabled else train_sampler,
        batch_sampler=train_sampler if graph_batching_enabled else None,
        args=args,
        use_pin_memory=use_pin_memory,
        rank=rank,
        loader_offset=0,
    )
    val_loader = build_dataloader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=None if graph_batching_enabled else val_sampler,
        batch_sampler=val_sampler if graph_batching_enabled else None,
        args=args,
        use_pin_memory=use_pin_memory,
        rank=rank,
        loader_offset=1000,
    )
    test_loader = build_dataloader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=None if graph_batching_enabled else test_sampler,
        batch_sampler=test_sampler if graph_batching_enabled else None,
        args=args,
        use_pin_memory=use_pin_memory,
        rank=rank,
        loader_offset=2000,
    )

    if is_main:
        print("Initializing model...")
    model = MIMICQuantificationModel(
        llm_model_name=args.llm_model,
        llm_freeze=args.freeze_llm,
        llm_device=device,
        llm_max_length=args.max_text_length,
        llm_dtype=args.llm_dtype,
        use_precomputed_text_embeddings=use_text_embedding_cache,
        precomputed_text_dim=(
            text_embedding_cache_info["embedding_dim"] if text_embedding_cache_info else None
        ),
        use_text_modal=args.use_text_modal,
        use_ts_modal=args.use_ts_modal,
        cross_modal_mode=args.cross_modal_mode,
        temporal_mode=args.temporal_mode,
        classifier_mode=args.classifier_mode,
        graph_views=graph_views,
        graph_fusion_mode=args.graph_fusion_mode,
        graph_prediction_head_mode=args.graph_prediction_head_mode,
        graph_layer_type=args.graph_layer_type,
        graph_view_feature_mode=args.graph_view_feature_mode,
        graph_prediction_mode=args.graph_prediction_mode,
        graph_sym_mode=args.graph_sym_mode,
        graph_anchor_edge_mode=args.graph_anchor_edge_mode,
        graph_non_global_backbone_blend=args.graph_non_global_backbone_blend,
        graph_anchor_star_weight=args.graph_anchor_star_weight,
        ts_input_dim=args.ts_input_dim,
        ts_bidirectional=args.ts_bidirectional,
        ts_hidden_dim=args.ts_hidden_dim,
        ts_encoder_type=args.ts_encoder_type,
        ts_num_layers=args.ts_num_layers,
        ts_dropout=args.ts_dropout,
        ts_transformer_heads=args.ts_transformer_heads,
        fusion_dim=args.fusion_dim,
        gnn_hidden_dim=args.gnn_hidden_dim,
        num_classes=1,
        k_neighbors=args.k,
        graph_min_similarity=args.graph_min_similarity,
        graph_group_prior_floor=args.graph_group_prior_floor,
        graph_group_prior_min_similarity=args.graph_group_prior_min_similarity,
        prediction_dropout=args.prediction_dropout,
    ).to(device)
    if is_distributed:
        ddp_find_unused_parameters = args.temporal_mode in {"pre_only", "post_only"}
        model = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=ddp_find_unused_parameters,
        )

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=args.lr)
    criterion = FocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma)
    scaler = create_grad_scaler(enabled=amp_enabled and amp_dtype == torch.float16)

    best_metric = initialize_best_metric(args.monitor_metric)
    best_ckpt_path = os.path.join(args.save_dir, "best_model.pt")
    best_ckpt_saved = False
    patience_counter = 0
    training_history = []

    if is_main:
        print("Starting training...")
    for epoch in range(args.epochs):
        if train_sampler is not None and hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)

        model.train()
        total_train_loss = torch.tensor(0.0, device=device)
        total_train_count = torch.tensor(0.0, device=device)
        found_non_finite = torch.tensor([0], device=device, dtype=torch.int32)
        non_finite_step = -1

        for step, batch in enumerate(train_loader):
            text_pre = batch["text_pre"]
            text_post = batch["text_post"]
            text_pre, text_post = maybe_move_text_batch(
                text_pre, text_post, device, non_blocking
            )
            ts_pre, ts_post = maybe_move_ts_batch(
                batch["ts_pre"], batch["ts_post"], device, non_blocking
            )
            labels = batch["labels"].to(device, non_blocking=non_blocking).unsqueeze(1)
            anchor_mask = batch.get("anchor_mask")
            if anchor_mask is None:
                anchor_mask = torch.ones(labels.size(0), dtype=torch.bool, device=device)
            else:
                anchor_mask = anchor_mask.to(device=device, non_blocking=non_blocking)

            optimizer.zero_grad(set_to_none=True)
            with maybe_autocast(device, amp_enabled, amp_dtype):
                probs, aux_weights = model(
                    text_pre,
                    text_post,
                    ts_pre,
                    ts_post,
                    graph_group_ids=batch.get("graph_group_ids"),
                    anchor_mask=anchor_mask,
                )
                probs_anchor = probs[anchor_mask]
                labels_anchor = labels[anchor_mask]
                loss = criterion(probs_anchor, labels_anchor)

            if not torch.isfinite(loss):
                found_non_finite[0] = 1
                non_finite_step = step
                break

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            batch_size_curr = labels_anchor.size(0)
            total_train_loss += loss.detach() * batch_size_curr
            total_train_count += batch_size_curr

            if is_main and step % args.log_every == 0:
                print(f"Epoch {epoch}, Batch {step}, Train Loss: {loss.item():.4f}")

            if args.max_train_batches is not None and (step + 1) >= args.max_train_batches:
                break

        if is_distributed:
            dist.all_reduce(found_non_finite, op=dist.ReduceOp.MAX)
        if found_non_finite.item() == 1:
            if is_main:
                if non_finite_step >= 0:
                    print(
                        f"Detected non-finite training loss at epoch {epoch}, batch {non_finite_step}. "
                        "Stopping this run early."
                    )
                else:
                    print("Detected non-finite training loss on at least one rank. Stopping this run early.")
            break

        if is_distributed:
            dist.all_reduce(total_train_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_train_count, op=dist.ReduceOp.SUM)
        avg_train_loss = (total_train_loss / torch.clamp(total_train_count, min=1.0)).item()

        val_metrics = evaluate(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
            world_size=world_size,
            is_distributed=is_distributed,
            threshold=args.eval_threshold,
            threshold_search_steps=args.threshold_search_steps,
            threshold_min=args.threshold_min,
            threshold_max=args.threshold_max,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            non_blocking=non_blocking,
            max_batches=args.max_eval_batches,
        )
        monitor_value = get_metric_value(val_metrics, args.monitor_metric)
        training_history.append(
            {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": val_metrics["loss"],
                "auc": val_metrics["auc"],
                "pr_auc": val_metrics["pr_auc"],
                "precision": val_metrics["precision"],
                "recall": val_metrics["recall"],
                "f1": val_metrics["f1"],
                "best_f1": val_metrics["best_f1"],
                "threshold": val_metrics["threshold"],
                "best_threshold": val_metrics["best_threshold"],
                "monitor_metric": args.monitor_metric,
                "monitor_value": monitor_value,
            }
        )

        model_to_save = model.module if is_distributed else model
        if is_main:
            print(
                f"Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | AUC: {val_metrics['auc']:.4f} | "
                f"PR-AUC: {val_metrics['pr_auc']:.4f} | Precision@{args.eval_threshold:.2f}: {val_metrics['precision']:.4f} | "
                f"Recall@{args.eval_threshold:.2f}: {val_metrics['recall']:.4f} | "
                f"F1@{args.eval_threshold:.2f}: {val_metrics['f1']:.4f} | "
                f"Best F1: {val_metrics['best_f1']:.4f} @ Thr={val_metrics['best_threshold']:.4f} | "
                f"{args.monitor_metric}={monitor_value:.4f}"
            )
            save_json(os.path.join(args.save_dir, "training_history.json"), training_history)

            if args.save_every_epoch:
                epoch_ckpt_path = os.path.join(args.save_dir, f"epoch_{epoch}.pt")
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model_to_save.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "metrics": training_history[-1],
                        "split_summary": split_summary,
                        "args": vars(args),
                    },
                    epoch_ckpt_path,
                )

        stop_flag = torch.tensor([0], device=device)
        if is_main:
            if is_better_metric(monitor_value, best_metric, args.monitor_metric, args.min_delta):
                best_metric = monitor_value
                patience_counter = 0
                best_ckpt_saved = True
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model_to_save.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "metrics": training_history[-1],
                        "split_summary": split_summary,
                        "args": vars(args),
                        "monitor_metric": args.monitor_metric,
                        "monitor_value": monitor_value,
                    },
                    best_ckpt_path,
                )
                print(
                    f"Saved new best model to {best_ckpt_path} "
                    f"(monitor: {args.monitor_metric}={monitor_value:.4f})"
                )
            else:
                patience_counter += 1
                print(f"No improvement for {patience_counter}/{args.patience} epochs")

            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                stop_flag[0] = 1

        if is_distributed:
            dist.broadcast(stop_flag, src=0)
        if stop_flag.item() == 1:
            break

    if is_main:
        save_json(os.path.join(args.save_dir, "training_history.json"), training_history)

    cleanup_distributed(is_distributed)

    if best_ckpt_saved and os.path.exists(best_ckpt_path) and is_main:
        checkpoint = torch.load(best_ckpt_path, map_location=device)
        model_to_eval = model.module if hasattr(model, "module") else model
        model_to_eval.load_state_dict(checkpoint["model_state_dict"])
        model_to_eval.eval()

        full_test_dataset = MIMICDataset(
            args.data_path,
            mode="test",
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.split_seed,
            split_by=args.split_by,
            text_embedding_cache_path=text_embedding_cache_path,
            include_text=args.use_text_modal,
            include_ts=args.use_ts_modal,
        )
        full_test_batch_sampler = None
        if args.graph_coherent_batches and args.classifier_mode == "gnn":
            index_cls = ExactGlobalNeighborIndex if args.graph_neighbor_index_mode == "exact" else ApproxGlobalNeighborIndex
            index_kwargs = dict(
                num_neighbors=args.graph_context_neighbors,
                num_projections=args.graph_projection_count,
                candidate_window=args.graph_candidate_window,
                text_dims_per_segment=args.graph_text_signature_dims,
            )
            if args.graph_neighbor_index_mode == "exact":
                index_kwargs.update(
                    build_device=args.graph_exact_build_device,
                    query_chunk_size=args.graph_exact_query_chunk_size,
                )
            full_test_neighbor_index = index_cls(
                full_test_dataset,
                seed=args.split_seed + 3000,
                **index_kwargs,
            )
            full_test_batch_sampler = GraphSubgraphBatchSampler(
                full_test_dataset,
                neighbor_index=full_test_neighbor_index,
                batch_size=args.batch_size,
                anchor_ratio=args.graph_anchor_ratio,
                shuffle=False,
                seed=args.seed + 3000,
                num_replicas=1,
                rank=0,
            )
        full_test_loader = build_dataloader(
            full_test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=None,
            batch_sampler=full_test_batch_sampler,
            args=args,
            use_pin_memory=use_pin_memory,
            rank=0,
            loader_offset=3000,
        )

        test_threshold = float(checkpoint.get("metrics", {}).get("best_threshold", args.eval_threshold))
        test_metrics = evaluate(
            model=model_to_eval,
            data_loader=full_test_loader,
            criterion=criterion,
            device=device,
            world_size=1,
            is_distributed=False,
            threshold=test_threshold,
            threshold_search_steps=1,
            threshold_min=args.threshold_min,
            threshold_max=args.threshold_max,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            non_blocking=non_blocking,
            max_batches=args.max_eval_batches,
        )

        print(
            f"Test | Loss: {test_metrics['loss']:.4f} | AUC: {test_metrics['auc']:.4f} | "
            f"PR-AUC: {test_metrics['pr_auc']:.4f} | "
            f"Precision@{test_threshold:.4f}: {test_metrics['precision']:.4f} | "
            f"Recall@{test_threshold:.4f}: {test_metrics['recall']:.4f} | "
            f"F1@{test_threshold:.4f}: {test_metrics['f1']:.4f} | "
            f"CM: {test_metrics['confusion_matrix']}"
        )
        save_json(
            os.path.join(args.save_dir, "test_metrics.json"),
            {
                "threshold": test_threshold,
                "loss": test_metrics["loss"],
                "auc": test_metrics["auc"],
                "pr_auc": test_metrics["pr_auc"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1": test_metrics["f1"],
                "confusion_matrix": test_metrics["confusion_matrix"],
                "num_samples": test_metrics["num_samples"],
                "monitor_metric": checkpoint.get("monitor_metric", args.monitor_metric),
                "monitor_value": checkpoint.get("monitor_value", None),
            },
        )
    elif is_main:
        print("Skipping final test evaluation because no compatible best checkpoint was saved in this run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path",
        type=str,
        default=str(DEFAULT_DATA_PATH),
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--save_dir",
        type=str,
        default=str(DEFAULT_CHECKPOINT_DIR),
    )
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min_delta", type=float, default=1e-4)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--ddp_backend", type=str, default="auto")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--split_by", choices=["stay", "subject"], default="subject")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--eval_threshold", type=float, default=0.5)
    parser.add_argument("--threshold_search_steps", type=int, default=99)
    parser.add_argument("--threshold_min", type=float, default=0.01)
    parser.add_argument("--threshold_max", type=float, default=0.99)
    parser.add_argument("--monitor_metric", choices=sorted(MONITOR_METRICS), default="pr_auc")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--max_text_length", type=int, default=512)
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    parser.add_argument("--llm_dtype", choices=["auto", "float16", "bfloat16"], default="auto")
    parser.add_argument("--amp_dtype", choices=["auto", "float16", "bfloat16"], default="auto")
    parser.add_argument(
        "--text_embedding_cache_path",
        type=str,
        default=str(DEFAULT_TEXT_CACHE_PATH),
    )
    parser.add_argument(
        "--use_text_embedding_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--freeze_llm",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--use_text_modal",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--use_ts_modal",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--cross_modal_mode", choices=["cross_attn", "co_attn", "concat", "gated", "weighted_sum", "late_fusion"], default="cross_attn")
    parser.add_argument("--temporal_mode", choices=["concat", "mean", "post_only", "pre_only"], default="concat")
    parser.add_argument("--classifier_mode", choices=["gnn", "mlp", "linear"], default="gnn")
    parser.add_argument("--graph_views", type=str, default="text,ts,global")
    parser.add_argument("--graph_fusion_mode", choices=["attention", "mean"], default="attention")
    parser.add_argument("--graph_prediction_head_mode", choices=["mlp", "linear"], default="mlp")
    parser.add_argument("--graph_layer_type", choices=["gcn", "gat", "edge_attn", "graphsage", "rescore_gcn", "gin"], default="gcn")
    parser.add_argument("--graph_view_feature_mode", choices=["shared", "per_view"], default="shared")
    parser.add_argument("--graph_prediction_mode", choices=["mixed", "graph_only"], default="mixed")
    parser.add_argument("--graph_sym_mode", choices=["max", "mean", "mutual"], default="max")
    parser.add_argument("--graph_anchor_edge_mode", choices=["all", "anchor_only"], default="all")
    parser.add_argument("--graph_non_global_backbone_blend", type=float, default=0.0)
    parser.add_argument("--graph_anchor_star_weight", type=float, default=0.0)
    parser.add_argument("--graph_min_similarity", type=float, default=0.05)
    parser.add_argument("--graph_group_prior_floor", type=float, default=0.0)
    parser.add_argument("--graph_group_prior_min_similarity", type=float, default=0.0)
    parser.add_argument(
        "--graph_coherent_batches",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--graph_context_neighbors", type=int, default=8)
    parser.add_argument("--graph_projection_count", type=int, default=4)
    parser.add_argument("--graph_candidate_window", type=int, default=24)
    parser.add_argument("--graph_text_signature_dims", type=int, default=12)
    parser.add_argument("--graph_neighbor_index_mode", choices=["approx", "exact"], default="approx")
    parser.add_argument("--graph_exact_build_device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--graph_exact_query_chunk_size", type=int, default=1024)
    parser.add_argument("--graph_anchor_ratio", type=float, default=0.625)
    parser.add_argument("--graph_gate_reg_weight", type=float, default=0.0)
    parser.add_argument("--graph_gate_min_mean", type=float, default=0.0)
    parser.add_argument("--ts_input_dim", type=int, default=15)
    parser.add_argument("--ts_hidden_dim", type=int, default=64)
    parser.add_argument("--ts_encoder_type", choices=["lstm", "gru", "tcn", "transformer"], default="lstm")
    parser.add_argument("--ts_num_layers", type=int, default=2)
    parser.add_argument("--ts_dropout", type=float, default=0.1)
    parser.add_argument("--ts_transformer_heads", type=int, default=4)
    parser.add_argument("--fusion_dim", type=int, default=128)
    parser.add_argument("--gnn_hidden_dim", type=int, default=64)
    parser.add_argument("--prediction_dropout", type=float, default=0.2)
    parser.add_argument("--ts_bidirectional", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--focal_alpha", type=float, default=0.25)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument(
        "--save_every_epoch",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--pin_memory",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--persistent_workers",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--tf32",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--cudnn_benchmark",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--matmul_precision",
        choices=["highest", "high", "medium"],
        default="high",
    )

    args = parser.parse_args()

    if not os.path.exists(args.data_path):
        print(f"Data file not found at {args.data_path}. Please run Module 1 first.")
    else:
        train(args)
