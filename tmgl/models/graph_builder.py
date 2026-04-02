import torch
import torch.nn.functional as F


def compute_similarity_matrix(features, metric="cosine"):
    if metric == "cosine":
        features = F.normalize(features, p=2, dim=1)
        sim_matrix = torch.mm(features, features.t())
        # Negative cosine neighbors are rarely clinically meaningful here.
        sim_matrix = torch.clamp(sim_matrix, min=0.0)
    elif metric == "euclidean":
        dist_matrix = torch.cdist(features, features, p=2)
        sim_matrix = torch.exp(-dist_matrix)
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    sim_matrix.fill_diagonal_(0.0)
    return sim_matrix


def build_knn_adj_from_similarity(
    sim_matrix,
    k=5,
    sym_mode="max",
    min_similarity=0.0,
    anchor_mask=None,
    anchor_edge_mode="all",
):
    batch_size = sim_matrix.size(0)
    if batch_size <= 1:
        return torch.zeros_like(sim_matrix)

    curr_k = min(k, batch_size - 1)
    if curr_k <= 0:
        return torch.zeros_like(sim_matrix)

    values, indices = torch.topk(sim_matrix, curr_k, dim=1)
    if min_similarity > 0.0:
        values = torch.where(values >= min_similarity, values, torch.zeros_like(values))

    adj = torch.zeros_like(sim_matrix)
    adj.scatter_(1, indices, values)

    if sym_mode == "max":
        adj = torch.max(adj, adj.t())
    elif sym_mode == "mean":
        adj = 0.5 * (adj + adj.t())
    elif sym_mode == "mutual":
        mutual_mask = (adj > 0.0) & (adj.t() > 0.0)
        adj = 0.5 * (adj + adj.t())
        adj = torch.where(mutual_mask, adj, torch.zeros_like(adj))
    else:
        raise ValueError(f"Unsupported sym_mode: {sym_mode}")

    if anchor_edge_mode == "anchor_only":
        if anchor_mask is None:
            raise ValueError("anchor_mask is required when anchor_edge_mode='anchor_only'")
        anchor_mask = anchor_mask.view(-1).to(device=adj.device, dtype=torch.bool)
        edge_mask = anchor_mask.unsqueeze(0) | anchor_mask.unsqueeze(1)
        adj = torch.where(edge_mask, adj, torch.zeros_like(adj))
    elif anchor_edge_mode != "all":
        raise ValueError(f"Unsupported anchor_edge_mode: {anchor_edge_mode}")

    return adj


def build_knn_adj(
    features,
    k=5,
    metric="cosine",
    sym_mode="max",
    min_similarity=0.0,
    anchor_mask=None,
    anchor_edge_mode="all",
):
    batch_size = features.size(0)
    if batch_size <= 1:
        return torch.zeros(batch_size, batch_size, device=features.device, dtype=features.dtype)

    sim_matrix = compute_similarity_matrix(features, metric=metric)
    return build_knn_adj_from_similarity(
        sim_matrix,
        k=k,
        sym_mode=sym_mode,
        min_similarity=min_similarity,
        anchor_mask=anchor_mask,
        anchor_edge_mode=anchor_edge_mode,
    )


def build_group_prior_adj_from_similarity(
    sim_matrix,
    group_ids,
    anchor_mask=None,
    min_similarity=0.0,
    floor=0.0,
):
    if group_ids is None:
        return torch.zeros_like(sim_matrix)

    group_ids = group_ids.view(-1).to(device=sim_matrix.device)
    valid = group_ids >= 0
    group_match = group_ids.unsqueeze(0) == group_ids.unsqueeze(1)
    valid_pair = valid.unsqueeze(0) & valid.unsqueeze(1)
    prior_mask = group_match & valid_pair

    if prior_mask.numel() == 0:
        return torch.zeros_like(sim_matrix)

    prior_mask.fill_diagonal_(False)

    if anchor_mask is not None:
        anchor_mask = anchor_mask.view(-1).to(device=sim_matrix.device, dtype=torch.bool)
        prior_mask = prior_mask & (anchor_mask.unsqueeze(0) | anchor_mask.unsqueeze(1))

    prior_adj = torch.where(prior_mask, sim_matrix, torch.zeros_like(sim_matrix))

    if min_similarity > 0.0:
        prior_adj = torch.where(
            prior_adj >= min_similarity,
            prior_adj,
            torch.zeros_like(prior_adj),
        )

    if floor > 0.0:
        # A prior floor is meant to guarantee anchor-context connectivity for
        # retrieved subgraph members, not only to rescale already-positive edges.
        prior_adj = torch.where(
            prior_mask,
            torch.clamp(prior_adj, min=floor),
            prior_adj,
        )

    return prior_adj


def build_anchor_star_adj(group_ids, anchor_mask, weight, device=None, dtype=None):
    if group_ids is None or anchor_mask is None or weight <= 0.0:
        return None

    group_ids = group_ids.view(-1)
    if device is None:
        device = group_ids.device
    if dtype is None:
        dtype = torch.float32

    group_ids = group_ids.to(device=device)
    anchor_mask = anchor_mask.view(-1).to(device=device, dtype=torch.bool)
    valid = group_ids >= 0
    same_group = group_ids.unsqueeze(0) == group_ids.unsqueeze(1)
    anchor_pair = anchor_mask.unsqueeze(0) ^ anchor_mask.unsqueeze(1)
    star_mask = same_group & anchor_pair & valid.unsqueeze(0) & valid.unsqueeze(1)
    adj = torch.zeros(group_ids.numel(), group_ids.numel(), device=device, dtype=dtype)
    if star_mask.any():
        adj = torch.where(star_mask, torch.full_like(adj, float(weight)), adj)
    return adj


class MultiplexGraphBuilder:
    def __init__(
        self,
        k=5,
        metric="cosine",
        sym_mode="max",
        min_similarity=0.0,
        anchor_edge_mode="all",
        group_prior_views=("global",),
        group_prior_floor=0.10,
        group_prior_min_similarity=0.0,
        non_global_backbone_view="global",
        non_global_backbone_blend=0.0,
        anchor_star_views=("global",),
        anchor_star_weight=0.0,
    ):
        self.k = k
        self.metric = metric
        self.sym_mode = sym_mode
        self.min_similarity = min_similarity
        self.anchor_edge_mode = anchor_edge_mode
        self.group_prior_views = tuple(group_prior_views)
        self.group_prior_floor = group_prior_floor
        self.group_prior_min_similarity = group_prior_min_similarity
        self.non_global_backbone_view = non_global_backbone_view
        self.non_global_backbone_blend = float(non_global_backbone_blend)
        self.anchor_star_views = tuple(anchor_star_views)
        self.anchor_star_weight = float(anchor_star_weight)

    def build_graph(self, features_by_view, group_ids=None, anchor_mask=None):
        graphs = {}
        sim_matrices = {}
        for view_name, features in features_by_view.items():
            view_features = features.detach()
            sim_matrices[view_name] = compute_similarity_matrix(view_features, metric=self.metric)

        backbone_sim = None
        if self.non_global_backbone_blend > 0.0:
            backbone_sim = sim_matrices.get(self.non_global_backbone_view)

        for view_name, sim_matrix in sim_matrices.items():
            curr_sim = sim_matrix
            if (
                backbone_sim is not None
                and view_name != self.non_global_backbone_view
            ):
                blend = self.non_global_backbone_blend
                curr_sim = (1.0 - blend) * curr_sim + blend * backbone_sim
                curr_sim.fill_diagonal_(0.0)

            adj = build_knn_adj_from_similarity(
                curr_sim,
                k=self.k,
                sym_mode=self.sym_mode,
                min_similarity=self.min_similarity,
                anchor_mask=anchor_mask,
                anchor_edge_mode=self.anchor_edge_mode,
            )
            if group_ids is not None and view_name in self.group_prior_views:
                prior_adj = build_group_prior_adj_from_similarity(
                    curr_sim,
                    group_ids=group_ids,
                    anchor_mask=anchor_mask,
                    min_similarity=self.group_prior_min_similarity,
                    floor=self.group_prior_floor,
                )
                adj = torch.max(adj, prior_adj)
            if (
                group_ids is not None
                and anchor_mask is not None
                and self.anchor_star_weight > 0.0
                and view_name in self.anchor_star_views
            ):
                star_adj = build_anchor_star_adj(
                    group_ids=group_ids,
                    anchor_mask=anchor_mask,
                    weight=self.anchor_star_weight,
                    device=adj.device,
                    dtype=adj.dtype,
                )
                if star_adj is not None:
                    adj = torch.max(adj, star_adj)
            graphs[view_name] = adj
        return graphs

    def build_graphs(self, e_text, e_ts, z_node):
        g_text = build_knn_adj(
            e_text,
            self.k,
            metric=self.metric,
            sym_mode=self.sym_mode,
            min_similarity=self.min_similarity,
        )
        g_ts = build_knn_adj(
            e_ts,
            self.k,
            metric=self.metric,
            sym_mode=self.sym_mode,
            min_similarity=self.min_similarity,
        )
        g_global = build_knn_adj(
            z_node,
            self.k,
            metric=self.metric,
            sym_mode=self.sym_mode,
            min_similarity=self.min_similarity,
        )
        return g_text, g_ts, g_global


def to_dense_adj(adj_or_edge_index, num_nodes):
    if adj_or_edge_index.dim() == 2 and adj_or_edge_index.size(0) == num_nodes:
        return adj_or_edge_index

    adj = torch.zeros(num_nodes, num_nodes, device=adj_or_edge_index.device)
    adj[adj_or_edge_index[0], adj_or_edge_index[1]] = 1.0
    adj = torch.max(adj, adj.t())
    return adj
