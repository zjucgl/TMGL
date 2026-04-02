import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleGCNLayer(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.2):
        super(SimpleGCNLayer, self).__init__()
        self.message_proj = nn.Linear(input_dim, output_dim)
        self.residual_proj = (
            nn.Identity() if input_dim == output_dim else nn.Linear(input_dim, output_dim)
        )
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _normalize_adj(adj_hat):
        degree = torch.sum(adj_hat, dim=1)
        d_inv_sqrt = torch.pow(degree, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
        d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
        return torch.mm(torch.mm(d_mat_inv_sqrt, adj_hat), d_mat_inv_sqrt)

    def forward(self, x, adj):
        batch_size = x.size(0)
        eye = torch.eye(batch_size, device=x.device, dtype=x.dtype)
        adj_hat = adj + eye
        norm_adj = self._normalize_adj(adj_hat)
        support = torch.mm(norm_adj, x)
        graph_update = self.message_proj(support)
        residual = self.residual_proj(x)
        output = self.norm(residual + self.dropout(graph_update))
        return F.relu(output)


class EdgeAwareGraphLayer(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.2, num_heads=4):
        super(EdgeAwareGraphLayer, self).__init__()
        if output_dim % num_heads != 0:
            num_heads = 1

        self.output_dim = output_dim
        self.num_heads = num_heads
        self.head_dim = output_dim // num_heads

        self.q_proj = nn.Linear(input_dim, output_dim)
        self.k_proj = nn.Linear(input_dim, output_dim)
        self.v_proj = nn.Linear(input_dim, output_dim)
        self.attn_out_proj = nn.Linear(output_dim, output_dim)
        self.support_proj = nn.Linear(input_dim, output_dim)
        self.residual_proj = (
            nn.Identity() if input_dim == output_dim else nn.Linear(input_dim, output_dim)
        )
        self.mix_gate = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _normalize_adj(adj_hat):
        degree = torch.sum(adj_hat, dim=1)
        d_inv_sqrt = torch.pow(degree, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
        d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
        return torch.mm(torch.mm(d_mat_inv_sqrt, adj_hat), d_mat_inv_sqrt)

    def forward(self, x, adj):
        batch_size = x.size(0)
        eye = torch.eye(batch_size, device=x.device, dtype=x.dtype)
        adj_hat = torch.clamp(adj + eye, min=0.0)
        norm_adj = self._normalize_adj(adj_hat)

        q = self.q_proj(x).view(batch_size, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, self.num_heads, self.head_dim)

        attn_scores = torch.einsum("ihd,jhd->hij", q, k) / math.sqrt(self.head_dim)
        edge_mask = adj_hat > 0
        edge_bias = torch.log(adj_hat.clamp_min(1e-6)).unsqueeze(0)
        attn_scores = attn_scores + edge_bias
        attn_scores = attn_scores.masked_fill(~edge_mask.unsqueeze(0), -1e9)
        attn = F.softmax(attn_scores, dim=-1)
        attn = self.dropout(attn)

        attn_context = torch.einsum("hij,jhd->ihd", attn, v).reshape(batch_size, self.output_dim)
        attn_update = self.attn_out_proj(attn_context)
        support_update = self.support_proj(torch.mm(norm_adj, x))
        mix_gate = self.mix_gate(torch.cat([attn_update, support_update], dim=-1))
        graph_update = mix_gate * attn_update + (1.0 - mix_gate) * support_update

        residual = self.residual_proj(x)
        output = self.norm(residual + self.dropout(graph_update))
        return F.relu(output)


class AdaptiveRescoreGraphLayer(nn.Module):
    """Re-score candidate graph edges with learnable node-pair affinity."""

    def __init__(self, input_dim, output_dim, dropout=0.2, min_edge_keep=0.15):
        super(AdaptiveRescoreGraphLayer, self).__init__()
        self.message_proj = nn.Linear(input_dim, output_dim)
        self.residual_proj = (
            nn.Identity() if input_dim == output_dim else nn.Linear(input_dim, output_dim)
        )
        self.edge_q_proj = nn.Linear(input_dim, output_dim, bias=False)
        self.edge_k_proj = nn.Linear(input_dim, output_dim, bias=False)
        self.prior_scale = nn.Parameter(torch.tensor(1.0))
        self.edge_bias = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
        self.min_edge_keep = float(min_edge_keep)

    @staticmethod
    def _normalize_adj(adj_hat):
        degree = torch.sum(adj_hat, dim=1)
        d_inv_sqrt = torch.pow(degree, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
        d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
        return torch.mm(torch.mm(d_mat_inv_sqrt, adj_hat), d_mat_inv_sqrt)

    def forward(self, x, adj):
        batch_size = x.size(0)
        eye = torch.eye(batch_size, device=x.device, dtype=x.dtype)
        candidate_adj = torch.clamp(adj, min=0.0)
        adj_hat = candidate_adj + eye

        q = F.normalize(self.edge_q_proj(x), p=2, dim=1)
        k = F.normalize(self.edge_k_proj(x), p=2, dim=1)
        learned_affinity = torch.mm(q, k.t())
        prior_term = torch.log(adj_hat.clamp_min(1e-6))
        gate_logits = learned_affinity + self.prior_scale * prior_term + self.edge_bias
        edge_gate = torch.sigmoid(gate_logits)
        edge_gate = self.min_edge_keep + (1.0 - self.min_edge_keep) * edge_gate
        adaptive_adj = adj_hat * edge_gate

        norm_adj = self._normalize_adj(adaptive_adj)
        support = torch.mm(norm_adj, x)
        graph_update = self.message_proj(support)
        residual = self.residual_proj(x)
        output = self.norm(residual + self.dropout(graph_update))
        return F.relu(output)


class GINLayer(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.2):
        super().__init__()
        self.eps = nn.Parameter(torch.tensor(0.0))
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
        )
        self.residual_proj = (
            nn.Identity() if input_dim == output_dim else nn.Linear(input_dim, output_dim)
        )
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        batch_size = x.size(0)
        eye = torch.eye(batch_size, device=x.device, dtype=x.dtype)
        adj_hat = torch.clamp(adj + eye, min=0.0)
        neigh = torch.mm(adj_hat, x)
        update = self.mlp((1.0 + self.eps) * x + neigh)
        update = self.norm(self.residual_proj(x) + self.dropout(update))
        return F.relu(update)


class GraphSAGELayer(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.2):
        super().__init__()
        self.self_proj = nn.Linear(input_dim, output_dim)
        self.neigh_proj = nn.Linear(input_dim, output_dim)
        self.residual_proj = (
            nn.Identity() if input_dim == output_dim else nn.Linear(input_dim, output_dim)
        )
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        batch_size = x.size(0)
        eye = torch.eye(batch_size, device=x.device, dtype=x.dtype)
        adj_hat = torch.clamp(adj + eye, min=0.0)
        degree = adj_hat.sum(dim=1, keepdim=True).clamp_min(1.0)
        neigh = torch.mm(adj_hat, x) / degree
        update = self.self_proj(x) + self.neigh_proj(neigh)
        update = self.norm(self.residual_proj(x) + self.dropout(update))
        return F.relu(update)


class PredictionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes=1, mode="mlp", dropout=0.2):
        super(PredictionHead, self).__init__()
        if mode == "linear":
            self.net = nn.Sequential(
                nn.Linear(input_dim, num_classes),
                nn.Sigmoid(),
            )
        elif mode == "mlp":
            reduced_dim = max(hidden_dim // 2, 1)
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, reduced_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(reduced_dim, num_classes),
                nn.Sigmoid(),
            )
        else:
            raise ValueError(f"Unsupported prediction head mode: {mode}")

    def forward(self, x):
        return self.net(x)


class AttentionFusion(nn.Module):
    def __init__(self, input_dim):
        super(AttentionFusion, self).__init__()
        self.attn_fc = nn.Linear(input_dim, 1)

    def forward(self, z_list, view_names):
        stacked = torch.stack(z_list, dim=1)
        scores = self.attn_fc(torch.tanh(stacked)).squeeze(-1)
        weights = F.softmax(scores, dim=1)
        z_final = torch.sum(stacked * weights.unsqueeze(-1), dim=1)
        weight_dict = {
            view_name: weights[:, idx]
            for idx, view_name in enumerate(view_names)
        }
        return z_final, weight_dict


class MeanFusion(nn.Module):
    def forward(self, z_list, view_names):
        stacked = torch.stack(z_list, dim=1)
        z_final = torch.mean(stacked, dim=1)
        num_views = stacked.size(1)
        weight = 1.0 / max(num_views, 1)
        weight_dict = {
            view_name: torch.full(
                (stacked.size(0),),
                weight,
                device=stacked.device,
                dtype=stacked.dtype,
            )
            for view_name in view_names
        }
        return z_final, weight_dict


class ResidualGraphFusion(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(ResidualGraphFusion, self).__init__()
        self.base_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )

    def forward(self, z_node, z_graph):
        z_base = self.base_proj(z_node)
        gate = self.gate(torch.cat([z_base, z_graph], dim=-1))
        z_final = gate * z_graph + (1.0 - gate) * z_base
        return z_final, z_base, gate


class MultiViewGNN(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        num_classes=1,
        view_names=("text", "ts", "global"),
        fusion_mode="attention",
        prediction_head_mode="mlp",
        layer_type="gcn",
        dropout=0.2,
        view_input_dims=None,
        view_feature_mode="shared",
        prediction_mode="mixed",
    ):
        super(MultiViewGNN, self).__init__()

        self.view_names = tuple(view_names)
        if not self.view_names:
            raise ValueError("MultiViewGNN requires at least one graph view")
        self.view_feature_mode = view_feature_mode
        self.prediction_mode = prediction_mode

        if self.view_feature_mode == "shared":
            self.input_proj = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.view_input_projs = None
        elif self.view_feature_mode == "per_view":
            if view_input_dims is None:
                raise ValueError("view_input_dims is required when view_feature_mode='per_view'")
            missing = [view_name for view_name in self.view_names if view_name not in view_input_dims]
            if missing:
                raise ValueError(f"Missing view_input_dims for graph views: {missing}")
            self.input_proj = None
            self.view_input_projs = nn.ModuleDict(
                {
                    view_name: nn.Sequential(
                        nn.Linear(view_input_dims[view_name], hidden_dim),
                        nn.LayerNorm(hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                    )
                    for view_name in self.view_names
                }
            )
        else:
            raise ValueError(f"Unsupported view_feature_mode: {view_feature_mode}")

        if layer_type == "gcn":
            layer_cls = SimpleGCNLayer
        elif layer_type in {"edge_attn", "gat"}:
            layer_cls = EdgeAwareGraphLayer
        elif layer_type == "rescore_gcn":
            layer_cls = AdaptiveRescoreGraphLayer
        elif layer_type == "graphsage":
            layer_cls = GraphSAGELayer
        elif layer_type == "gin":
            layer_cls = GINLayer
        else:
            raise ValueError(f"Unsupported graph layer type: {layer_type}")

        self.gcn_layers = nn.ModuleDict(
            {
                view_name: layer_cls(hidden_dim, hidden_dim, dropout=dropout)
                for view_name in self.view_names
            }
        )

        if fusion_mode == "attention" and len(self.view_names) > 1:
            self.fusion = AttentionFusion(hidden_dim)
        elif fusion_mode == "mean" or len(self.view_names) == 1:
            self.fusion = MeanFusion()
        else:
            raise ValueError(f"Unsupported graph fusion mode: {fusion_mode}")

        self.residual_fusion = ResidualGraphFusion(input_dim=input_dim, hidden_dim=hidden_dim)
        self.graph_classifier = PredictionHead(
            input_dim=hidden_dim,
            hidden_dim=output_dim,
            num_classes=num_classes,
            mode=prediction_head_mode,
            dropout=dropout,
        )
        if self.prediction_mode == "mixed":
            self.base_classifier = PredictionHead(
                input_dim=input_dim,
                hidden_dim=output_dim,
                num_classes=num_classes,
                mode=prediction_head_mode,
                dropout=dropout,
            )
            self.prediction_gate = nn.Sequential(
                nn.Linear(input_dim + hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
                nn.Sigmoid(),
            )
        elif self.prediction_mode == "graph_only":
            self.base_classifier = None
            self.prediction_gate = None
        else:
            raise ValueError(f"Unsupported prediction_mode: {prediction_mode}")

    def forward(self, z_node, adj_matrices, view_features=None, return_representations=False):
        if self.view_feature_mode == "shared":
            shared_x = self.input_proj(z_node)
        else:
            if view_features is None:
                raise ValueError("view_features is required when view_feature_mode='per_view'")
            shared_x = None

        z_views = []
        z_view_dict = {}
        for view_name in self.view_names:
            if view_name not in adj_matrices:
                raise KeyError(f"Missing adjacency matrix for graph view: {view_name}")
            if self.view_feature_mode == "shared":
                view_x = shared_x
            else:
                if view_name not in view_features:
                    raise KeyError(f"Missing node features for graph view: {view_name}")
                view_x = self.view_input_projs[view_name](view_features[view_name])
            view_out = self.gcn_layers[view_name](view_x, adj_matrices[view_name])
            z_views.append(view_out)
            z_view_dict[view_name] = view_out

        z_graph, weights = self.fusion(z_views, self.view_names)
        z_final, z_base, residual_gate = self.residual_fusion(z_node, z_graph)
        weights["residual_gate_mean"] = residual_gate.mean(dim=1)
        graph_prob = self.graph_classifier(z_final)
        representations = {
            "z_views": z_view_dict,
            "z_graph": z_graph,
            "z_base": z_base,
            "z_final": z_final,
            "residual_gate": residual_gate,
        }
        if self.prediction_mode == "graph_only":
            weights["prediction_gate"] = torch.ones(z_node.size(0), device=z_node.device, dtype=z_node.dtype)
            if return_representations:
                return graph_prob, weights, representations
            return graph_prob, weights

        base_prob = self.base_classifier(z_node)
        prediction_gate = self.prediction_gate(torch.cat([z_node, z_final], dim=-1))
        weights["prediction_gate"] = prediction_gate.view(-1)
        prob = prediction_gate * graph_prob + (1.0 - prediction_gate) * base_prob
        representations["base_prob"] = base_prob
        representations["graph_prob"] = graph_prob
        representations["prediction_gate"] = prediction_gate
        if return_representations:
            return prob, weights, representations
        return prob, weights
