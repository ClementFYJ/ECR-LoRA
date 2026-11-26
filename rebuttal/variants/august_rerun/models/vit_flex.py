"""Single-path ViT with a task-free dictionary of functional LoRA experts."""

from __future__ import annotations

import torch
import torch.nn as nn

from models.flex_components import FunctionalExpertBank
from models.vit_ecrlora import _create_vision_transformer


class FLEXVisionTransformer(nn.Module):
    def __init__(
        self,
        variant="vit_base_patch16_224_in21k",
        pretrained=True,
        sessions=20,
        split=6,
        topk=6,
        temperature=0.05,
        budget_temperature=0.1,
        response_scale=1.0,
        gate_mode="self_addressed",
    ):
        super().__init__()
        self.dim, self.depth = 768, 12
        self.split = int(split)
        self.topk = int(topk)
        self.temperature = float(temperature)
        self.budget_temperature = float(budget_temperature)
        if not 0 < self.split < self.depth:
            raise ValueError("FLEX split must lie strictly inside the ViT")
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
        self.expert_bank = FunctionalExpertBank(
            depth=self.depth - self.split,
            dim=self.dim,
            response_scale=float(response_scale),
            gate_mode=str(gate_mode),
        )
        self.provisional_ids = []
        self._suffix_forward_calls = 0

    @property
    def feature_dim(self):
        return self.dim

    def reset_forward_counters(self):
        self._suffix_forward_calls = 0

    @property
    def suffix_forward_calls(self):
        return int(self._suffix_forward_calls)

    def forward_prefix_tokens(self, images):
        tokens = self.backbone.prepare_tokens(images)
        for block_index in range(self.split):
            tokens = self.backbone.blocks[block_index](tokens)
        return tokens

    def routing_feature_from_prefix(self, prefix_tokens):
        return prefix_tokens[:, 0, :]

    def extract_routing_feature(self, images):
        return self.routing_feature_from_prefix(self.forward_prefix_tokens(images))

    def append_experts(
        self, count, created_stage, routing_centers, support_thresholds=None
    ):
        self.provisional_ids = self.expert_bank.append_experts(
            count,
            created_stage=created_stage,
            routing_centers=routing_centers,
            support_thresholds=support_thresholds,
        )
        self.expert_bank.freeze_except(self.provisional_ids)
        return list(self.provisional_ids)

    def route(self, routing_feature, plastic_slots=0, dense_route=False):
        return self.expert_bank.route(
            routing_feature,
            topk=self.topk,
            temperature=self.temperature,
            provisional_ids=self.provisional_ids,
            plastic_slots=int(plastic_slots),
            dense=bool(dense_route),
        )

    def provisional_responsibility(self, routing_features):
        return self.expert_bank.dense_new_responsibility(
            routing_features,
            self.provisional_ids,
            temperature=self.budget_temperature,
        )

    def _forward_suffix_block(self, tokens, absolute_block_index, selected, weights):
        block = self.backbone.blocks[int(absolute_block_index)]
        hidden = block.norm1(tokens)
        batch_size, seq_len, channels = hidden.shape
        qkv = block.attn.qkv(hidden)
        q, k, v = qkv.chunk(3, dim=-1)
        relative_index = int(absolute_block_index) - self.split
        q = q + self.expert_bank.mixed_delta(
            hidden, relative_index, "q", selected, weights
        )
        v = v + self.expert_bank.mixed_delta(
            hidden, relative_index, "v", selected, weights
        )
        attention = block.attn._attention_output(
            q, k, v, batch_size, seq_len, channels
        )
        tokens = tokens + block.drop_path1(block.ls1(attention))
        tokens = tokens + block.drop_path2(block.ls2(block.mlp(block.norm2(tokens))))
        return tokens

    def forward_from_prefix(
        self, prefix_tokens, routing_feature, plastic_slots=0, dense_route=False
    ):
        selected, weights, scores = self.route(
            routing_feature,
            plastic_slots=plastic_slots,
            dense_route=dense_route,
        )
        tokens = prefix_tokens
        self._suffix_forward_calls += 1
        for block_index in range(self.split, self.depth):
            tokens = self._forward_suffix_block(
                tokens, block_index, selected, weights
            )
        tokens = self.backbone.norm(tokens)
        return tokens[:, 0, :], selected, weights, scores

    def forward(self, images, plastic_slots=0, dense_route=False):
        prefix = self.forward_prefix_tokens(images)
        routing_feature = self.routing_feature_from_prefix(prefix)
        features, selected, weights, scores = self.forward_from_prefix(
            prefix,
            routing_feature,
            plastic_slots=plastic_slots,
            dense_route=dense_route,
        )
        return {
            "features": features,
            "routing_feature": routing_feature,
            "selected": selected,
            "weights": weights,
            "scores": scores,
        }
