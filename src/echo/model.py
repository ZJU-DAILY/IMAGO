"""ECHO's dual-track DMoE node scorer, copied from sources/ECHO-anonymous/DMoE.py.

Only the experiment switches (ablation_type) are removed; layers, attention, gating and scoring are
unchanged.
"""
import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MoE(nn.Module):
    def __init__(self, input_dim: int, expert_dim: int, num_experts: int, output_dim: int = None):
        super(MoE, self).__init__()
        self.num_experts = num_experts
        self.output_dim = output_dim or expert_dim
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_dim),
                nn.ReLU(),
                nn.Linear(expert_dim, self.output_dim)
            ) for _ in range(num_experts)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([expert(x) for expert in self.experts], dim=1)


class SemanticTrack(nn.Module):
    def __init__(self, embed_dim: int, num_fusion_experts: int = 8, expert_dim: int = 512):
        super(SemanticTrack, self).__init__()
        self.embed_dim = embed_dim
        self.d_k = embed_dim
        self.W_q_text = nn.Linear(embed_dim, self.d_k)
        self.W_k_text = nn.Linear(embed_dim, self.d_k)
        self.W_v_text = nn.Linear(embed_dim, self.d_k)
        self.W_q_img = nn.Linear(embed_dim, self.d_k)
        self.W_k_img = nn.Linear(embed_dim, self.d_k)
        self.W_v_img = nn.Linear(embed_dim, self.d_k)
        unified_input_dim = 2 * embed_dim + 2 * self.d_k
        gate_input_dim = embed_dim + 2 * embed_dim
        self.cross_modal_moe = MoE(unified_input_dim, expert_dim, num_fusion_experts)
        self.gate_mlp = nn.Linear(gate_input_dim, num_fusion_experts)

    def forward(self, node_features_batch: Dict[str, torch.Tensor],
                query_embedding_batch: torch.Tensor) -> torch.Tensor:
        g_text = node_features_batch["cg_text_embedding"]
        g_img = node_features_batch["cg_image_embedding"]
        H_text = node_features_batch["fg_text_embeddings"]
        H_img = node_features_batch["fg_image_embeddings"]
        fg_text_exists = node_features_batch["fg_text_exists"]
        fg_image_exists = node_features_batch["fg_image_exists"]
        cg_text_exists = node_features_batch["cg_text_exists"]
        cg_image_exists = node_features_batch["cg_image_exists"]

        Q_text = self.W_q_text(query_embedding_batch).unsqueeze(1)
        K_text = self.W_k_text(H_text)
        V_text = self.W_v_text(H_text)
        scores_text = torch.matmul(Q_text, K_text.transpose(-2, -1)) / math.sqrt(self.d_k)
        alpha_text = F.softmax(scores_text, dim=-1)
        z_text = torch.matmul(alpha_text, V_text).squeeze(1)

        Q_img = self.W_q_img(query_embedding_batch).unsqueeze(1)
        K_img = self.W_k_img(H_img)
        V_img = self.W_v_img(H_img)
        scores_img = torch.matmul(Q_img, K_img.transpose(-2, -1)) / math.sqrt(self.d_k)
        alpha_img = F.softmax(scores_img, dim=-1)
        z_img = torch.matmul(alpha_img, V_img).squeeze(1)

        z_text = z_text * fg_text_exists
        g_text = g_text * cg_text_exists
        z_img = z_img * fg_image_exists
        g_img = g_img * cg_image_exists
        unified_input = torch.cat([z_text, g_text, z_img, g_img], dim=-1)
        gate_input = torch.cat([query_embedding_batch, g_text, g_img], dim=-1)
        gate_weights = F.softmax(self.gate_mlp(gate_input), dim=-1)
        expert_outputs = self.cross_modal_moe.forward(unified_input)
        return torch.sum(gate_weights.unsqueeze(-1) * expert_outputs, dim=1)


class StructuralTrack(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=1):
        super(StructuralTrack, self).__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=d_model * 2, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attention_query = nn.Parameter(torch.randn(1, d_model))

    def forward(self, V_seq_hat):
        H = self.transformer(V_seq_hat)
        attn_weights = torch.matmul(H, self.attention_query.T).squeeze(-1)
        alpha = torch.softmax(attn_weights, dim=1)
        return torch.bmm(alpha.unsqueeze(1), H).squeeze(1)


class DMoE(nn.Module):
    def __init__(self, embed_dim: int, max_hops: int = 6,
                 num_semantic_fusion_experts: int = 8, num_struct_layers: int = 4, struct_dim=128, num_struct_heads=4,
                 num_final_fusion_experts: int = 8, expert_dim: int = 512):
        super(DMoE, self).__init__()
        self.embed_dim = embed_dim
        self.max_hops = max_hops
        self.semantic_track = SemanticTrack(embed_dim=embed_dim, num_fusion_experts=num_semantic_fusion_experts,
                                            expert_dim=expert_dim)
        self.struct_track = StructuralTrack(d_model=struct_dim, nhead=num_struct_heads, num_layers=num_struct_layers)
        final_expert_input_dim = expert_dim + struct_dim
        gate_input_dim = expert_dim + struct_dim + embed_dim
        self.final_moe = MoE(final_expert_input_dim, expert_dim, num_final_fusion_experts)
        self.final_gate_mlp = nn.Linear(gate_input_dim, num_final_fusion_experts)
        self.score_layer = nn.Linear(expert_dim, 1)

    def forward(self, node_features_batch: Dict[str, torch.Tensor], node_struct_features_batch: torch.Tensor,
                query_embedding_batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Z_v_fused_batch = self.semantic_track.forward(node_features_batch, query_embedding_batch)
        S_v_fused_batch = self.struct_track.forward(node_struct_features_batch)
        expert_input_batch = torch.cat([Z_v_fused_batch, S_v_fused_batch], dim=-1)
        gate_input_batch = torch.cat([Z_v_fused_batch, S_v_fused_batch, query_embedding_batch], dim=-1)
        final_gate_weights_batch = F.softmax(self.final_gate_mlp(gate_input_batch), dim=-1)
        final_expert_outputs_batch = self.final_moe.forward(expert_input_batch)
        Z_v_final_batch = torch.sum(final_gate_weights_batch.unsqueeze(-1) * final_expert_outputs_batch, dim=1)
        score_batch = torch.sigmoid(self.score_layer(Z_v_final_batch))
        return Z_v_final_batch, score_batch
