import torch
import torch.nn as nn

from tmgl.models.fusion import CrossModalAttention, GatedFusion, TemporalFusion, WeightedSumFusion
from tmgl.models.ts_encoder import TSEncoder
from tmgl.models.graph_builder import MultiplexGraphBuilder, to_dense_adj
from tmgl.models.gnn_models import MultiViewGNN, PredictionHead


VALID_GRAPH_VIEWS = {"text", "ts", "global"}


class ModalConcatFusion(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim * 2, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, left, right):
        return self.net(torch.cat([left, right], dim=-1))


class MIMICQuantificationModel(nn.Module):
    def __init__(
        self,
        llm_model_name="Qwen/Qwen-3B",
        llm_freeze=True,
        llm_device=None,
        llm_max_length=512,
        llm_dtype="auto",
        use_precomputed_text_embeddings=False,
        precomputed_text_dim=None,
        use_text_modal=True,
        use_ts_modal=True,
        cross_modal_mode="cross_attn",
        temporal_mode="concat",
        classifier_mode="gnn",
        graph_views=("text", "ts", "global"),
        graph_fusion_mode="attention",
        graph_prediction_head_mode="mlp",
        graph_layer_type="gcn",
        graph_view_feature_mode="shared",
        graph_prediction_mode="mixed",
        graph_sym_mode="max",
        graph_anchor_edge_mode="all",
        graph_non_global_backbone_blend=0.0,
        graph_anchor_star_weight=0.0,
        ts_input_dim=15,
        ts_bidirectional=True,
        ts_hidden_dim=64,
        ts_encoder_type="lstm",
        ts_num_layers=2,
        ts_dropout=0.1,
        ts_transformer_heads=4,
        fusion_dim=128,
        gnn_hidden_dim=64,
        num_classes=1,
        k_neighbors=5,
        graph_min_similarity=0.05,
        graph_group_prior_floor=0.0,
        graph_group_prior_min_similarity=0.0,
        prediction_dropout=0.2,
    ):
        super().__init__()

        self.use_text_modal = use_text_modal
        self.use_ts_modal = use_ts_modal
        self.cross_modal_mode = "cross_attn" if cross_modal_mode == "co_attn" else cross_modal_mode
        self.temporal_mode = temporal_mode
        self.classifier_mode = classifier_mode
        self.graph_views = tuple(graph_views)
        self.graph_view_feature_mode = graph_view_feature_mode

        if not (self.use_text_modal or self.use_ts_modal):
            raise ValueError("At least one modality must be enabled")
        invalid_views = set(self.graph_views) - VALID_GRAPH_VIEWS
        if invalid_views:
            raise ValueError(f"Unsupported graph views: {sorted(invalid_views)}")
        if classifier_mode == "gnn":
            if "text" in self.graph_views and not self.use_text_modal:
                raise ValueError("Graph view 'text' requires use_text_modal=True")
            if "ts" in self.graph_views and not self.use_ts_modal:
                raise ValueError("Graph view 'ts' requires use_ts_modal=True")
        if self.cross_modal_mode == "late_fusion" and classifier_mode == "gnn":
            raise ValueError("late_fusion is intended for non-graph baselines; use classifier_mode=mlp or linear")

        self.use_precomputed_text_embeddings = use_precomputed_text_embeddings and self.use_text_modal
        if self.use_text_modal:
            if self.use_precomputed_text_embeddings:
                if precomputed_text_dim is None:
                    raise ValueError("precomputed_text_dim is required when using cached text embeddings")
                self.llm_encoder = None
                llm_input_dim = precomputed_text_dim
            else:
                from tmgl.models.llm_encoder import LLMEncoder

                self.llm_encoder = LLMEncoder(
                    model_name=llm_model_name,
                    freeze=llm_freeze,
                    device=llm_device,
                    max_length=llm_max_length,
                    model_dtype=llm_dtype,
                )
                llm_input_dim = self.llm_encoder.hidden_size
            self.llm_proj = nn.Linear(llm_input_dim, fusion_dim)
        else:
            self.llm_encoder = None
            self.llm_proj = None

        if self.use_ts_modal:
            self.ts_encoder = TSEncoder(
                input_size=ts_input_dim,
                hidden_size=ts_hidden_dim,
                num_layers=ts_num_layers,
                dropout=ts_dropout,
                bidirectional=ts_bidirectional,
                encoder_type=ts_encoder_type,
                num_heads=ts_transformer_heads,
            )
            self.ts_proj = nn.Linear(self.ts_encoder.output_dim, fusion_dim)
        else:
            self.ts_encoder = None
            self.ts_proj = None

        self.cross_attn_pre = None
        self.cross_attn_post = None
        self.modal_fusion_pre = None
        self.modal_fusion_post = None
        self.text_temporal_fusion = None
        self.ts_temporal_fusion = None
        self.text_classifier = None
        self.ts_classifier = None

        if self.use_text_modal and self.use_ts_modal:
            if self.cross_modal_mode == "cross_attn":
                self.cross_attn_pre = CrossModalAttention(fusion_dim, fusion_dim, fusion_dim, fusion_dim)
                self.cross_attn_post = CrossModalAttention(fusion_dim, fusion_dim, fusion_dim, fusion_dim)
            elif self.cross_modal_mode == "concat":
                self.modal_fusion_pre = ModalConcatFusion(fusion_dim, fusion_dim, dropout=prediction_dropout)
                self.modal_fusion_post = ModalConcatFusion(fusion_dim, fusion_dim, dropout=prediction_dropout)
            elif self.cross_modal_mode == "gated":
                self.modal_fusion_pre = GatedFusion(fusion_dim, fusion_dim, dropout=prediction_dropout)
                self.modal_fusion_post = GatedFusion(fusion_dim, fusion_dim, dropout=prediction_dropout)
            elif self.cross_modal_mode == "weighted_sum":
                self.modal_fusion_pre = WeightedSumFusion(fusion_dim, fusion_dim, dropout=prediction_dropout)
                self.modal_fusion_post = WeightedSumFusion(fusion_dim, fusion_dim, dropout=prediction_dropout)
            elif self.cross_modal_mode == "late_fusion":
                self.text_temporal_fusion = TemporalFusion(fusion_dim, fusion_dim)
                self.ts_temporal_fusion = TemporalFusion(fusion_dim, fusion_dim)
                head_mode = classifier_mode if classifier_mode in {"mlp", "linear"} else "mlp"
                self.text_classifier = PredictionHead(
                    input_dim=fusion_dim,
                    hidden_dim=gnn_hidden_dim,
                    num_classes=num_classes,
                    mode=head_mode,
                    dropout=prediction_dropout,
                )
                self.ts_classifier = PredictionHead(
                    input_dim=fusion_dim,
                    hidden_dim=gnn_hidden_dim,
                    num_classes=num_classes,
                    mode=head_mode,
                    dropout=prediction_dropout,
                )
            else:
                raise ValueError(f"Unsupported cross_modal_mode: {self.cross_modal_mode}")

        if temporal_mode == "concat":
            self.temporal_fusion = TemporalFusion(fusion_dim, fusion_dim)
        elif temporal_mode in {"mean", "post_only", "pre_only"}:
            self.temporal_fusion = None
        else:
            raise ValueError(f"Unsupported temporal_mode: {temporal_mode}")

        self.graph_builder = MultiplexGraphBuilder(
            k=k_neighbors,
            sym_mode=graph_sym_mode,
            min_similarity=graph_min_similarity,
            anchor_edge_mode=graph_anchor_edge_mode,
            non_global_backbone_blend=graph_non_global_backbone_blend,
            group_prior_views=("global",),
            group_prior_floor=graph_group_prior_floor,
            group_prior_min_similarity=graph_group_prior_min_similarity,
            anchor_star_views=self.graph_views,
            anchor_star_weight=graph_anchor_star_weight,
        )

        if classifier_mode == "gnn":
            graph_view_input_dims = None
            if graph_view_feature_mode == "per_view":
                graph_view_input_dims = {"global": fusion_dim}
                if self.use_text_modal:
                    graph_view_input_dims["text"] = fusion_dim * 3
                if self.use_ts_modal:
                    graph_view_input_dims["ts"] = fusion_dim * 3
            self.gnn = MultiViewGNN(
                input_dim=fusion_dim,
                hidden_dim=gnn_hidden_dim,
                output_dim=gnn_hidden_dim,
                num_classes=num_classes,
                view_names=self.graph_views,
                fusion_mode=graph_fusion_mode,
                prediction_head_mode=graph_prediction_head_mode,
                layer_type=graph_layer_type,
                dropout=prediction_dropout,
                view_input_dims=graph_view_input_dims,
                view_feature_mode=graph_view_feature_mode,
                prediction_mode=graph_prediction_mode,
            )
            self.classifier = None
        elif classifier_mode in {"mlp", "linear"}:
            self.gnn = None
            self.classifier = PredictionHead(
                input_dim=fusion_dim,
                hidden_dim=gnn_hidden_dim,
                num_classes=num_classes,
                mode=classifier_mode,
                dropout=prediction_dropout,
            )
        else:
            raise ValueError(f"Unsupported classifier_mode: {classifier_mode}")

    def _encode_text(self, text_pre, text_post):
        if not self.use_text_modal:
            return None
        if torch.is_tensor(text_pre):
            device = self.llm_proj.weight.device
            e_text_pre = text_pre.to(device=device, dtype=torch.float32)
            e_text_post = text_post.to(device=device, dtype=torch.float32)
        else:
            if self.llm_encoder is None:
                raise RuntimeError("Received raw text input but no LLM encoder is initialized")
            e_text_pre = self.llm_encoder(text_pre)
            e_text_post = self.llm_encoder(text_post)
        return {"pre": self.llm_proj(e_text_pre), "post": self.llm_proj(e_text_post)}

    def _encode_ts(self, ts_pre, ts_post):
        if not self.use_ts_modal:
            return None
        ts_seq_pre, ts_pool_pre = self.ts_encoder(ts_pre)
        ts_seq_post, ts_pool_post = self.ts_encoder(ts_post)
        return {
            "seq_pre": self.ts_proj(ts_seq_pre),
            "seq_post": self.ts_proj(ts_seq_post),
            "pool_pre": self.ts_proj(ts_pool_pre),
            "pool_post": self.ts_proj(ts_pool_post),
        }

    def _build_temporal_representation(self, h_before, h_after):
        if self.temporal_mode == "concat":
            return self.temporal_fusion(h_before, h_after)
        if self.temporal_mode == "mean":
            return (h_before + h_after) / 2
        if self.temporal_mode == "post_only":
            return h_after
        return h_before

    def _build_modal_representation(self, text_features, ts_features, return_attention=False):
        attn_maps = {}
        if self.use_text_modal and not self.use_ts_modal:
            before, after = text_features["pre"], text_features["post"]
            return (before, after, attn_maps) if return_attention else (before, after)
        if self.use_ts_modal and not self.use_text_modal:
            before, after = ts_features["pool_pre"], ts_features["pool_post"]
            return (before, after, attn_maps) if return_attention else (before, after)

        if self.cross_modal_mode == "cross_attn":
            if return_attention:
                before, before_attn = self.cross_attn_pre(
                    text_features["pre"].unsqueeze(1),
                    ts_features["seq_pre"],
                    ts_features["seq_pre"],
                    return_attention=True,
                )
                after, after_attn = self.cross_attn_post(
                    text_features["post"].unsqueeze(1),
                    ts_features["seq_post"],
                    ts_features["seq_post"],
                    return_attention=True,
                )
                attn_maps["cross_attn_pre_heads"] = before_attn.squeeze(2)
                attn_maps["cross_attn_post_heads"] = after_attn.squeeze(2)
                attn_maps["cross_attn_pre"] = before_attn.mean(dim=1).squeeze(1)
                attn_maps["cross_attn_post"] = after_attn.mean(dim=1).squeeze(1)
                before = before.squeeze(1)
                after = after.squeeze(1)
            else:
                before = self.cross_attn_pre(
                    text_features["pre"].unsqueeze(1),
                    ts_features["seq_pre"],
                    ts_features["seq_pre"],
                ).squeeze(1)
                after = self.cross_attn_post(
                    text_features["post"].unsqueeze(1),
                    ts_features["seq_post"],
                    ts_features["seq_post"],
                ).squeeze(1)
        else:
            before = self.modal_fusion_pre(text_features["pre"], ts_features["pool_pre"])
            after = self.modal_fusion_post(text_features["post"], ts_features["pool_post"])
        return (before, after, attn_maps) if return_attention else (before, after)

    def _build_graph_features(self, text_features, ts_features, z_node):
        graph_features = {"global": z_node}
        if text_features is not None:
            text_delta = text_features["post"] - text_features["pre"]
            graph_features["text"] = torch.cat([text_features["pre"], text_features["post"], text_delta], dim=-1)
        if ts_features is not None:
            ts_delta = ts_features["pool_post"] - ts_features["pool_pre"]
            graph_features["ts"] = torch.cat([ts_features["pool_pre"], ts_features["pool_post"], ts_delta], dim=-1)
        return {view_name: graph_features[view_name] for view_name in self.graph_views}

    def _forward_late_fusion(self, text_features, ts_features):
        text_node = self.text_temporal_fusion(text_features["pre"], text_features["post"])
        ts_node = self.ts_temporal_fusion(ts_features["pool_pre"], ts_features["pool_post"])
        text_prob = self.text_classifier(text_node)
        ts_prob = self.ts_classifier(ts_node)
        prob = 0.5 * (text_prob + ts_prob)
        batch_size = prob.size(0)
        device = prob.device
        dtype = prob.dtype
        weights = {
            "late_fusion_text_weight": torch.full((batch_size,), 0.5, device=device, dtype=dtype),
            "late_fusion_ts_weight": torch.full((batch_size,), 0.5, device=device, dtype=dtype),
        }
        return prob, weights

    def forward(
        self,
        text_pre,
        text_post,
        ts_pre,
        ts_post,
        graph_group_ids=None,
        anchor_mask=None,
        return_attention=False,
        return_representations=False,
    ):
        text_features = self._encode_text(text_pre, text_post)
        ts_features = self._encode_ts(ts_pre, ts_post)
        representations = {}

        if self.cross_modal_mode == "late_fusion" and self.use_text_modal and self.use_ts_modal:
            return self._forward_late_fusion(text_features, ts_features)

        if return_attention:
            h_before, h_after, attention_maps = self._build_modal_representation(
                text_features,
                ts_features,
                return_attention=True,
            )
        else:
            h_before, h_after = self._build_modal_representation(text_features, ts_features)
            attention_maps = {}
        z_node = self._build_temporal_representation(h_before, h_after)
        if return_representations:
            if self.use_text_modal and self.use_ts_modal:
                representations["z_initial"] = torch.cat(
                    [
                        text_features["pre"],
                        text_features["post"],
                        ts_features["pool_pre"],
                        ts_features["pool_post"],
                    ],
                    dim=-1,
                )
            elif self.use_text_modal:
                representations["z_initial"] = torch.cat(
                    [text_features["pre"], text_features["post"]],
                    dim=-1,
                )
            else:
                representations["z_initial"] = torch.cat(
                    [ts_features["pool_pre"], ts_features["pool_post"]],
                    dim=-1,
                )
            representations["h_before"] = h_before
            representations["h_after"] = h_after
            representations["z_node"] = z_node

        if self.classifier_mode == "gnn":
            graph_features = self._build_graph_features(text_features, ts_features, z_node)
            edge_indices = self.graph_builder.build_graph(
                graph_features,
                group_ids=graph_group_ids,
                anchor_mask=anchor_mask,
            )
            batch_size = z_node.size(0)
            adj_matrices = {
                view_name: to_dense_adj(edge_indices[view_name], batch_size)
                for view_name in self.graph_views
            }
            gnn_view_features = graph_features if self.graph_view_feature_mode == "per_view" else None
            if return_representations:
                prob, weights, graph_representations = self.gnn(
                    z_node,
                    adj_matrices,
                    view_features=gnn_view_features,
                    return_representations=True,
                )
                representations.update(graph_representations)
                representations["graph_features"] = graph_features
            else:
                prob, weights = self.gnn(z_node, adj_matrices, view_features=gnn_view_features)
        else:
            prob = self.classifier(z_node)
            weights = {}

        if attention_maps:
            weights.update(attention_maps)
        if return_representations:
            return prob, weights, representations
        return prob, weights
