from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CFSGConfig:
    n_channels: int = 18
    expanded_channels: int = 108
    feature_dim: int = 128
    num_rules: int = 16
    temperature: float = 0.5
    graph_neighbors: int = 8
    graph_hidden_dim: int = 64
    transformer_layers: int = 2
    attention_heads: int = 4
    transformer_dropout: float = 0.1


class CFSG(nn.Module):
    """EEG encoder → context → fuzzy rules → graph → Sugeno inference."""

    def __init__(self, config: CFSGConfig | None = None):
        super().__init__()
        self.config = config or CFSGConfig()
        c = self.config
        if c.num_rules < 2 or c.temperature <= 0 or c.graph_neighbors < 0:
            raise ValueError("Require K >= 2, positive temperature and nonnegative neighbors.")
        self.encoder = SharedEEGEncoder(c.n_channels, c.expanded_channels, c.feature_dim)
        self.context = ContextAwareMechanism(
            c.feature_dim, c.transformer_layers, c.attention_heads, c.transformer_dropout
        )
        self.antecedent = FuzzyRuleAntecedent(c.feature_dim, c.num_rules)
        self.membership = FuzzyMembershipFunction(c.temperature)
        self.rule_graph = DynamicRuleGraph(c)
        self.inference = SugenoFuzzyInference(c.num_rules)

    def forward(self, eeg: torch.Tensor) -> dict[str, torch.Tensor]:
        if eeg.ndim != 3 or eeg.size(1) != self.config.n_channels:
            raise ValueError(f"Expected [batch, {self.config.n_channels}, time].")

        features = self.encoder(eeg)
        context = self.context(features)

        # IF context c_i belongs to fuzzy region AR_ik ...
        centers, offsets = self.antecedent(context)
        firing = self.membership(context, centers)
        enhanced_firing = self.rule_graph(firing)

        # THEN rule k contributes its two class scores weighted by its firing.
        logits, contributions = self.inference(enhanced_firing)
        return {
            "logits": logits,                                  # [B, 2]
            "probabilities": logits.softmax(dim=-1),
            "rule_activation": firing,                         # [B, K]
            "graph_activation": enhanced_firing,               # [B, K]
            "rule_consequents": self.inference.consequents,    # [K, 2]
            "rule_contributions": contributions,               # [B, K, 2]
            "dynamic_centers": centers,                        # [B, K, D]
            "rule_offsets": offsets,
            "offset_regularization": offsets.square().mean(),
            "features": features,
            "context_features": context,
        }


class FuzzyRuleAntecedent(nn.Module):

    def __init__(self, feature_dim: int, num_rules: int):
        super().__init__()
        self.base_centers = nn.Parameter(torch.randn(num_rules, feature_dim) * 0.1)
        self.offset_network = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(feature_dim, num_rules * feature_dim),
        )

    def forward(self, context):
        offsets = self.offset_network(context).reshape(len(context), *self.base_centers.shape)
        shared = F.normalize(self.base_centers, dim=-1)
        centers = F.normalize(shared.unsqueeze(0) + offsets, dim=-1)
        return centers, offsets


class FuzzyMembershipFunction(nn.Module):

    def __init__(self, temperature: float):
        super().__init__()
        self.temperature = temperature

    def forward(self, context, centers):
        similarity = F.cosine_similarity(context[:, None, :], centers, dim=-1)
        return F.softmax(similarity / self.temperature, dim=1)


class DynamicRuleGraph(nn.Module):

    def __init__(self, config: CFSGConfig):
        super().__init__()
        self.neighbors = config.graph_neighbors
        self.gcn1 = nn.Linear(config.num_rules, config.graph_hidden_dim, bias=False)
        self.gcn2 = nn.Linear(config.graph_hidden_dim, config.num_rules, bias=False)

    @torch.no_grad()
    def normalized_adjacency(self, firing):
        # Only neighbor selection is discrete. Gradients flow through node features.
        batch = firing.size(0)
        k = min(self.neighbors, batch - 1)
        unit = F.normalize(firing, dim=1)
        similarity = unit @ unit.T
        similarity.fill_diagonal_(-torch.inf)
        neighbors = similarity.topk(k, dim=1).indices

        # Symmetric union of the neighbor lists plus one self-loop per sample.
        edges = torch.zeros_like(similarity).scatter_(1, neighbors, 1.0)
        adjacency = torch.maximum(edges, edges.T)
        adjacency.fill_diagonal_(1.0)
        inv_sqrt_degree = adjacency.sum(dim=1).rsqrt()
        return inv_sqrt_degree[:, None] * adjacency * inv_sqrt_degree[None, :]

    def forward(self, firing):
        adjacency = self.normalized_adjacency(firing)
        hidden = F.leaky_relu(adjacency @ self.gcn1(firing), negative_slope=0.1)
        scores = adjacency @ self.gcn2(hidden)
        return F.softmax(scores, dim=1)


class SugenoFuzzyInference(nn.Module):

    def __init__(self, num_rules: int):
        super().__init__()
        self.consequents = nn.Parameter(torch.empty(num_rules, 2))
        nn.init.normal_(self.consequents, std=0.02)

    def forward(self, enhanced_firing):
        # [B, K, 1] * [1, K, 2] gives both contributions of every rule.
        contributions = enhanced_firing.unsqueeze(-1) * self.consequents.unsqueeze(0)
        logits = contributions.sum(dim=1)
        return logits, contributions


# EEG representation and inter-sample context
class ChannelTemporalAttention(nn.Module):

    def __init__(self, in_channels: int = 18, expanded_channels: int = 108):
        super().__init__()
        hidden = max(expanded_channels // 4, 1)

        self.channel_expansion = nn.Conv1d(
            in_channels, expanded_channels, kernel_size=1
        )
        self.channel_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.channel_max_pool = nn.AdaptiveMaxPool1d(1)

        self.channel_mlp = nn.Sequential(
            nn.Linear(expanded_channels, hidden),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(hidden, expanded_channels),
        )

        self.temporal_conv = nn.Conv1d(
            in_channels=2, out_channels=1, kernel_size=7, padding=3
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 18, T]
        x = self.channel_expansion(x)  # [B, 108, T]

        avg_c = self.channel_avg_pool(x).squeeze(-1)
        max_c = self.channel_max_pool(x).squeeze(-1)
        channel_weight = torch.sigmoid(
            self.channel_mlp(avg_c) + self.channel_mlp(max_c)
        ).unsqueeze(-1)
        x = x * channel_weight

        avg_t = x.mean(dim=1, keepdim=True)
        max_t = x.amax(dim=1, keepdim=True)
        temporal_weight = torch.sigmoid(
            self.temporal_conv(torch.cat((avg_t, max_t), dim=1))
        )
        return x * temporal_weight


class ResidualBlock1D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(channels)
        self.activation = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.activation(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.activation(x + residual)


class SharedEEGEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 18,
        expanded_channels: int = 108,
        feature_dim: int = 128,
    ):
        super().__init__()
        self.attention = ChannelTemporalAttention(
            in_channels=in_channels,
            expanded_channels=expanded_channels,
        )
        self.residual_blocks = nn.Sequential(
            ResidualBlock1D(expanded_channels),
            ResidualBlock1D(expanded_channels),
        )
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(expanded_channels, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attention(x)
        x = self.residual_blocks(x)
        x = self.global_pool(x)
        return self.projection(x)


class ContextAwareMechanism(nn.Module):

    def __init__(
        self,
        feature_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=feature_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # [B, D] -> [1, B, D], so self-attention is across samples.
        return self.transformer(z.unsqueeze(0)).squeeze(0)



@dataclass
class FUATLoss:
    total: torch.Tensor
    classification: torch.Tensor
    alignment: torch.Tensor
    entropy: torch.Tensor
    rule_regularization: torch.Tensor
    source_weights: torch.Tensor
    target_weights: torch.Tensor


def normalized_rule_entropy(
    target_rule_activation: torch.Tensor,
    eps: float = 1e-8,
):
    num_rules = target_rule_activation.size(1)
    entropy = -(
        target_rule_activation
        * torch.log(target_rule_activation.clamp_min(eps))
    ).sum(dim=1)

    entropy_norm = entropy / torch.log(
        torch.tensor(float(num_rules), device=target_rule_activation.device)
    ).clamp_min(eps)

    target_weights = (1.0 - entropy_norm).clamp(0.0, 1.0)
    return entropy_norm, target_weights


def source_transferability_weights(
    source_rule_activation: torch.Tensor,
    target_rule_activation: torch.Tensor,
    minimum_weight: float = 0.05,
    eps: float = 1e-8,
):
    target_prototype = target_rule_activation.mean(dim=0, keepdim=True)
    distances = torch.linalg.vector_norm(
        source_rule_activation - target_prototype, ord=2, dim=1
    )
    normalized_distances = distances / (distances.mean().detach() + eps)
    weights = torch.exp(-normalized_distances)
    return weights.clamp(min=minimum_weight, max=1.0)


def weighted_prototype(
    activations: torch.Tensor,
    weights: torch.Tensor,
    eps: float = 1e-8,
):
    weights = weights.detach()
    return (
        (activations * weights.unsqueeze(1)).sum(dim=0)
        / (weights.sum() + eps)
    )


def fuat_objective(
    source_logits: torch.Tensor,
    source_labels: torch.Tensor,
    source_rule_activation: torch.Tensor,
    target_rule_activation: torch.Tensor,
    source_offset_regularization: torch.Tensor,
    target_offset_regularization: torch.Tensor,
    lambda_alignment: float = 0.1,
    lambda_entropy: float = 0.05,
    lambda_rule: float = 0.01,
    minimum_source_weight: float = 0.05,
    eps: float = 1e-8,
) -> FUATLoss:

    source_weights = source_transferability_weights(
        source_rule_activation,
        target_rule_activation,
        minimum_weight=minimum_source_weight,
        eps=eps,
    )
    target_entropy, target_weights = normalized_rule_entropy(
        target_rule_activation, eps=eps
    )

    ce = F.cross_entropy(
        source_logits,
        source_labels.long(),
        reduction="none",
    )
    classification = (
        (source_weights.detach() * ce).sum()
        / (source_weights.sum().detach() + eps)
    )

    source_prototype = weighted_prototype(
        source_rule_activation, source_weights, eps
    )
    target_prototype = weighted_prototype(
        target_rule_activation, target_weights, eps
    )
    alignment = (source_prototype - target_prototype).square().sum()

    entropy = (
        (target_weights.detach() * target_entropy).sum()
        / (target_weights.sum().detach() + eps)
    )

    rule_regularization = (
        source_offset_regularization + target_offset_regularization
    )

    total = (
        classification
        + lambda_alignment * alignment
        + lambda_entropy * entropy
        + lambda_rule * rule_regularization
    )

    return FUATLoss(
        total=total,
        classification=classification,
        alignment=alignment,
        entropy=entropy,
        rule_regularization=rule_regularization,
        source_weights=source_weights,
        target_weights=target_weights,
    )

