"""Full-depth unified additive adapter used only by the GE-SIER study."""
from __future__ import annotations

import torch
import torch.nn as nn

from models.unified_ge_sier import (
    UnifiedAdditiveLoRA,
    initialize_spectral_rows,
    update_layerwise_history_sketch,
    update_layerwise_moment_sketch,
)
from models.vit_ecrlora import _create_vision_transformer


def _summarize_tokens(tokens, mode):
    mode = str(mode).lower().replace("-", "_")
    tokens = tokens.detach().float()
    if mode == "cls":
        return tokens[:, 0, :]
    if mode == "cls_mean":
        patch_mean = (
            tokens[:, 1:, :].mean(dim=1)
            if tokens.size(1) > 1
            else tokens[:, 0, :]
        )
        return torch.cat((tokens[:, 0, :], patch_mean), dim=0)
    if mode == "all":
        return tokens.reshape(-1, tokens.size(-1))
    raise ValueError("unified observation mode must be cls, cls_mean, or all")


class UnifiedGESIERBackbone(nn.Module):
    """Frozen ViT plus one globally executed, continually merged adapter.

    Each Q/V projection owns one persistent dense update and one temporary
    rank-r factorization.  A task trains only its temporary factors; committing
    adds ``B_t A_t`` exactly to the persistent update.  Thus inference always
    follows one 12-block trajectory and does not route or all-scan experts.
    """

    def __init__(
        self,
        variant="vit_base_patch16_224_in21k",
        pretrained=True,
        sessions=2,
        rank=10,
        scale=1.0,
        sketch_rank=64,
        token_mode="cls_mean",
        merge_mode="dense_base",
    ):
        super().__init__()
        self.dim, self.depth = 768, 12
        self.rank = int(rank)
        self.sketch_rank = int(sketch_rank)
        self.token_mode = str(token_mode).lower().replace("-", "_")
        self.merge_mode = str(merge_mode).lower().replace("-", "_")
        if self.token_mode not in {"cls", "cls_mean", "all"}:
            raise ValueError("unsupported unified observation token mode")
        if self.sketch_rank <= 0 or self.sketch_rank > self.dim:
            raise ValueError("unified sketch rank must lie in [1, dim]")
        if self.merge_mode not in {"dense_base", "cumulative_matrix"}:
            raise ValueError("unified merge mode must be dense_base or cumulative_matrix")

        self.backbone = _create_vision_transformer(
            variant,
            pretrained=bool(pretrained),
            patch_size=16,
            embed_dim=self.dim,
            depth=self.depth,
            num_heads=12,
            n_tasks=int(sessions),
            rank=1,
            specific_rank=1,
            msa=[0, 0, 0],
            shared_pos=[],
            specific_pos=[],
            seed_A_from_core=False,
        )
        if isinstance(getattr(self.backbone, "head", None), nn.Linear):
            self.backbone.head = nn.Identity()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)

        self.q_adapters = nn.ModuleList(
            [
                UnifiedAdditiveLoRA(
                    self.dim,
                    self.rank,
                    scale=scale,
                    keep_cumulative=self.merge_mode == "cumulative_matrix",
                )
                for _ in range(self.depth)
            ]
        )
        self.v_adapters = nn.ModuleList(
            [
                UnifiedAdditiveLoRA(
                    self.dim,
                    self.rank,
                    scale=scale,
                    keep_cumulative=self.merge_mode == "cumulative_matrix",
                )
                for _ in range(self.depth)
            ]
        )
        self.register_buffer(
            "historical_basis_state",
            torch.zeros(self.depth, self.sketch_rank, self.dim),
        )
        self.register_buffer(
            "historical_energy_state",
            torch.zeros(self.depth, self.sketch_rank),
        )
        self.register_buffer(
            "historical_size_state",
            torch.zeros(self.depth, dtype=torch.long),
        )
        self.register_buffer(
            "historical_risk_basis_state",
            torch.zeros(self.depth, self.sketch_rank, self.dim),
        )
        self.register_buffer(
            "historical_risk_energy_state",
            torch.zeros(self.depth, self.sketch_rank),
        )
        self.register_buffer(
            "historical_risk_size_state",
            torch.zeros(self.depth, dtype=torch.long),
        )
        self.register_buffer(
            "historical_gradient_basis_state",
            torch.zeros(self.depth, self.sketch_rank, self.dim),
        )
        self.register_buffer(
            "historical_gradient_energy_state",
            torch.zeros(self.depth, self.sketch_rank),
        )
        self.register_buffer(
            "historical_gradient_size_state",
            torch.zeros(self.depth, dtype=torch.long),
        )
        self._last_initialization = []

    @property
    def feature_dim(self):
        return self.dim

    def historical_sketch(self, layer):
        layer = int(layer)
        active = int(self.historical_size_state[layer].item())
        return (
            self.historical_basis_state[layer, :active],
            self.historical_energy_state[layer, :active],
        )

    def historical_risk_sketch(self, layer):
        layer = int(layer)
        active = int(self.historical_risk_size_state[layer].item())
        return (
            self.historical_risk_basis_state[layer, :active],
            self.historical_risk_energy_state[layer, :active],
        )

    def historical_gradient_sketch(self, layer):
        layer = int(layer)
        active = int(self.historical_gradient_size_state[layer].item())
        return (
            self.historical_gradient_basis_state[layer, :active],
            self.historical_gradient_energy_state[layer, :active],
        )

    def core_functional_risk_sketch(self, split=6):
        """Return the single shared-interface risk coordinate for P4 audits."""
        split = int(split)
        if not 0 <= split < self.depth:
            raise ValueError("core split must index a Transformer block input")
        return self.historical_risk_sketch(split)

    def _forward_block(self, tokens, layer):
        block = self.backbone.blocks[int(layer)]
        hidden = block.norm1(tokens)
        batch, sequence, channels = hidden.shape
        qkv = block.attn.qkv(hidden)
        query, key, value = qkv.chunk(3, dim=-1)
        query = query + self.q_adapters[int(layer)](hidden)
        value = value + self.v_adapters[int(layer)](hidden)
        attention = block.attn._attention_output(
            query, key, value, batch, sequence, channels
        )
        tokens = tokens + block.drop_path1(block.ls1(attention))
        tokens = tokens + block.drop_path2(block.ls2(block.mlp(block.norm2(tokens))))
        return tokens

    def forward_features(self, images, return_observations=False):
        tokens = self.backbone.prepare_tokens(images)
        observations = []
        for layer in range(self.depth):
            if return_observations:
                observations.append(_summarize_tokens(tokens, self.token_mode))
            tokens = self._forward_block(tokens, layer)
        features = self.backbone.norm(tokens)[:, 0, :]
        if return_observations:
            return features, observations
        return features

    def forward_features_with_risk_trace(self, images):
        """Differentiable forward exposing every layer input for risk moments."""
        tokens = self.backbone.prepare_tokens(images).detach().requires_grad_(True)
        traces = []
        for layer in range(self.depth):
            tokens.retain_grad()
            traces.append(tokens)
            tokens = self._forward_block(tokens, layer)
        return self.backbone.norm(tokens)[:, 0, :], traces

    def forward(self, images):
        return self.forward_features(images, return_observations=False)

    @torch.no_grad()
    def begin_task(
        self,
        observations,
        mode,
        candidate_rank=40,
        ridge=0.05,
        seed=0,
        row_norm=1.0,
        current_risk_observations=None,
    ):
        if len(observations) != self.depth:
            raise ValueError("one initialization observation matrix is required per layer")
        normalized_mode = str(mode).lower().replace("-", "_")
        train_A = normalized_mode == "naive"
        if normalized_mode == "functional_utility_risk_ge":
            if current_risk_observations is None or len(current_risk_observations) != self.depth:
                raise ValueError("functional utility GE requires one current risk matrix per layer")
        records = []
        for layer, values in enumerate(observations):
            denominator = "activation"
            basis, energy = self.historical_sketch(layer)
            if normalized_mode in {"functional_risk_ge", "functional_utility_risk_ge"}:
                basis, energy = self.historical_risk_sketch(layer)
                denominator = "functional_risk"
            elif normalized_mode in {"hardorth", "hard_orthogonal"}:
                gradient_basis, gradient_energy = self.historical_gradient_sketch(layer)
                if gradient_basis.size(0) > 0:
                    basis, energy = gradient_basis, gradient_energy
                    denominator = "gradient"
            numerator_values = (
                current_risk_observations[layer]
                if normalized_mode == "functional_utility_risk_ge"
                else values
            )
            rows, stats = initialize_spectral_rows(
                normalized_mode,
                numerator_values.to(self.historical_basis_state.device),
                basis,
                energy,
                rank=self.rank,
                candidate_rank=int(candidate_rank),
                ridge=float(ridge),
                seed=int(seed) + 101 * int(layer),
                row_norm=float(row_norm),
            )
            self.q_adapters[layer].begin_task(rows, train_A=train_A)
            self.v_adapters[layer].begin_task(rows, train_A=train_A)
            record = {
                "layer": int(layer),
                "mode": normalized_mode,
                "samples": int(values.size(0)),
                "historical_rank": int(basis.size(0)),
                "train_A": bool(train_A),
                "denominator": denominator,
                "numerator": (
                    "functional_utility"
                    if normalized_mode == "functional_utility_risk_ge"
                    else "activation"
                ),
            }
            for key, value in stats.items():
                if torch.is_tensor(value):
                    if value.numel() == 1:
                        record[key] = float(value.item())
                elif isinstance(value, (int, float, str, bool)):
                    record[key] = value
            records.append(record)
        self._last_initialization = records
        return records

    @torch.no_grad()
    def commit_current(self):
        records = []
        for layer, (query, value) in enumerate(zip(self.q_adapters, self.v_adapters)):
            if self.merge_mode == "dense_base":
                qkv_weight = self.backbone.blocks[layer].attn.qkv.weight
                query_stats = query.commit_into_(qkv_weight[: self.dim])
                value_stats = value.commit_into_(qkv_weight[2 * self.dim : 3 * self.dim])
            else:
                query_stats = query.commit_current()
                value_stats = value.commit_current()
            record = {
                "layer": int(layer),
                "merge_mode": self.merge_mode,
                "q_delta_norm": query_stats["delta_norm"],
                "v_delta_norm": value_stats["delta_norm"],
            }
            for prefix, stats in (("q", query_stats), ("v", value_stats)):
                for key, metric in stats.items():
                    if key != "delta_norm":
                        record["{}_{}".format(prefix, key)] = metric
            records.append(record)
        return records

    @torch.no_grad()
    def update_historical_sketch(self, observations, task, seed):
        return update_layerwise_history_sketch(
            self.historical_basis_state,
            self.historical_energy_state,
            self.historical_size_state,
            observations,
            rank=self.sketch_rank,
            seed=int(seed) + 1009 * int(task),
        )

    @torch.no_grad()
    def update_functional_sketches(
        self,
        risk_observations,
        gradient_observations,
        task,
        seed,
    ):
        risk = update_layerwise_moment_sketch(
            self.historical_risk_basis_state,
            self.historical_risk_energy_state,
            self.historical_risk_size_state,
            risk_observations,
            rank=self.sketch_rank,
            seed=int(seed) + 2003 * int(task) + 17,
        )
        gradient = update_layerwise_moment_sketch(
            self.historical_gradient_basis_state,
            self.historical_gradient_energy_state,
            self.historical_gradient_size_state,
            gradient_observations,
            rank=self.sketch_rank,
            seed=int(seed) + 2003 * int(task) + 31,
        )
        return {"risk": risk, "gradient": gradient}

    def freeze_for_current_task(self):
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for adapter in list(self.q_adapters) + list(self.v_adapters):
            if bool(adapter.current_active.item()):
                # begin_task records whether A belongs to the naive trainable
                # control; all analytic variants keep A fixed and train B only.
                adapter.current_B.requires_grad_(True)
                adapter.current_A.requires_grad_(bool(adapter.current_train_A.item()))

    def current_trainable_parameters(self):
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def cumulative_parameter_count(self):
        return sum(
            int(adapter.cumulative_weight.numel()) if adapter.cumulative_weight is not None else 0
            for adapter in list(self.q_adapters) + list(self.v_adapters)
        )
