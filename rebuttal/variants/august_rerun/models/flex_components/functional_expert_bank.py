"""Task-free functional LoRA experts for FLEX.

Unlike FARAD atoms, a FLEX expert has no learned external key and no owner used
by the gate.  Its first suffix LoRA-A vectors are both the executed down
projection and the self-addressing directions.  ``created_stage`` is diagnostic
metadata only and never enters routing.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FunctionalExpert(nn.Module):
    """One functional rank-one Q/V capsule spanning a Transformer suffix."""

    def __init__(
        self,
        depth,
        dim,
        created_stage=-1,
        routing_center=None,
        support_threshold=-1.0,
    ):
        super().__init__()
        self.depth, self.dim = int(depth), int(dim)
        self.lora_A = nn.Parameter(torch.empty(self.depth, 2, self.dim))
        self.lora_B = nn.Parameter(torch.zeros(self.depth, 2, self.dim))
        self.register_buffer(
            "created_stage", torch.tensor(int(created_stage), dtype=torch.long)
        )
        self.register_buffer("active", torch.tensor(True, dtype=torch.bool))
        self.register_buffer("semantic_key", torch.zeros(self.dim))
        self.register_buffer(
            "support_threshold", torch.tensor(float(support_threshold))
        )
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        if routing_center is not None:
            center = F.normalize(torch.as_tensor(routing_center).float(), dim=0)
            if center.shape != (self.dim,):
                raise ValueError("routing_center must have shape [dim]")
            with torch.no_grad():
                # Q and V share an initial semantic cell, but immediately
                # become independent trainable functional directions.
                self.lora_A[0, 0].copy_(center)
                self.lora_A[0, 1].copy_(center)
                self.semantic_key.copy_(center)
        else:
            with torch.no_grad():
                self.semantic_key.copy_(F.normalize(self.lora_A[0].mean(dim=0), dim=0))


class FunctionalExpertBank(nn.Module):
    """Global, task-free expert dictionary with LoRA-A self-addressing."""

    PROJECTIONS = {"q": 0, "v": 1}

    def __init__(self, depth=6, dim=768, response_scale=1.0, gate_mode="self_addressed"):
        super().__init__()
        self.depth, self.dim = int(depth), int(dim)
        self.response_scale = float(response_scale)
        self.gate_mode = str(gate_mode)
        if self.gate_mode not in {
            "self_addressed",
            "semantic_cell",
            "compact_cell",
            "owned_function",
            "associative_read",
        }:
            raise ValueError(
                "gate_mode must be self_addressed, semantic_cell, compact_cell, "
                "owned_function, or associative_read"
            )
        self.experts = nn.ModuleList()

    def append_experts(
        self,
        count,
        created_stage=-1,
        routing_centers=None,
        support_thresholds=None,
    ):
        count = int(count)
        if count <= 0:
            raise ValueError("at least one expert must be appended")
        if routing_centers is not None and tuple(routing_centers.shape) != (count, self.dim):
            raise ValueError("routing_centers must have shape [count, dim]")
        if support_thresholds is not None and tuple(support_thresholds.shape) != (count,):
            raise ValueError("support_thresholds must have shape [count]")
        start = len(self.experts)
        for offset in range(count):
            center = None if routing_centers is None else routing_centers[offset]
            threshold = (
                -1.0
                if support_thresholds is None
                else float(support_thresholds[offset].item())
            )
            expert = FunctionalExpert(
                self.depth,
                self.dim,
                created_stage=created_stage,
                routing_center=center,
                support_threshold=threshold,
            )
            if self.gate_mode == "associative_read" and center is not None:
                # Associative read/value separation: the same stable semantic
                # read direction gates and activates every layer, while B is
                # the only learned value.  No routing loss touches the read.
                with torch.no_grad():
                    normalized = F.normalize(torch.as_tensor(center).float(), dim=0)
                    expert.lora_A.copy_(
                        normalized[None, None, :].expand_as(expert.lora_A)
                    )
            self.experts.append(expert)
        return list(range(start, len(self.experts)))

    def active_expert_ids(self):
        return [
            index for index, expert in enumerate(self.experts)
            if bool(expert.active.item())
        ]

    @torch.no_grad()
    def set_active_(self, expert_ids, active):
        for expert_id in expert_ids:
            self.experts[int(expert_id)].active.fill_(bool(active))

    def freeze_except(self, expert_ids):
        trainable = set(int(value) for value in expert_ids)
        for expert_id, expert in enumerate(self.experts):
            selected = expert_id in trainable
            expert.lora_A.requires_grad_(
                selected and self.gate_mode != "associative_read"
            )
            expert.lora_B.requires_grad_(selected)

    def created_stage_tensor(self):
        if not self.experts:
            return torch.empty(0, dtype=torch.long)
        return torch.stack([expert.created_stage for expert in self.experts])

    def response_scores(self, cls_feature, active_only=False):
        """Compute the exact cheap gate from executed LoRA-A directions."""
        if not self.experts:
            raise RuntimeError("cannot score an empty functional expert bank")
        if cls_feature.ndim != 2 or cls_feature.size(-1) != self.dim:
            raise ValueError("cls_feature must be [batch, dim]")
        expert_ids = self.active_expert_ids() if active_only else list(range(len(self.experts)))
        if not expert_ids:
            raise RuntimeError("cannot score a bank without active experts")
        hidden = F.normalize(F.layer_norm(cls_feature, (self.dim,)), dim=-1)
        if self.gate_mode in {"semantic_cell", "compact_cell", "associative_read"}:
            keys = torch.stack(
                [self.experts[index].semantic_key for index in expert_ids], dim=0
            )
            response = hidden @ F.normalize(keys, dim=-1).transpose(0, 1)
        else:
            routing_a = torch.stack(
                [self.experts[index].lora_A[0] for index in expert_ids], dim=0
            )
            routing_a = F.normalize(routing_a, dim=-1)
            response = torch.einsum(
                "bd,emd->bem", hidden, routing_a
            ).square().mean(dim=-1)
        return self.response_scale * response

    def route(
        self,
        cls_feature,
        topk,
        temperature=0.5,
        provisional_ids=None,
        plastic_slots=0,
        dense=False,
    ):
        active_ids = self.active_expert_ids()
        if not active_ids:
            raise RuntimeError("cannot route without active functional experts")
        topk = min(int(topk), len(active_ids))
        if topk <= 0 or float(temperature) <= 0.0:
            raise ValueError("topk and temperature must be positive")
        active_scores = self.response_scores(cls_feature, active_only=True)
        active_id_tensor = torch.tensor(active_ids, device=cls_feature.device, dtype=torch.long)

        if bool(dense):
            # Training-only continuation: every cheap rank-one function receives
            # classification signal before the same gate is hardened to Top-K.
            # The total residual scale remains matched to sparse inference.
            local_selected = torch.arange(
                len(active_ids), device=cls_feature.device, dtype=torch.long
            )[None, :].expand(cls_feature.size(0), -1)
            values = active_scores
            selected = active_id_tensor[local_selected]
            weights = float(topk) * torch.softmax(values / float(temperature), dim=1)
            scores = cls_feature.new_full(
                (cls_feature.size(0), len(self.experts)), float("-inf")
            )
            scores[:, active_id_tensor] = active_scores
            return selected, weights, scores

        provisional = set(int(value) for value in (provisional_ids or []))
        provisional = provisional.intersection(active_ids)
        plastic_slots = min(max(0, int(plastic_slots)), topk, len(provisional))
        if plastic_slots > 0:
            new_local = [index for index, value in enumerate(active_ids) if value in provisional]
            old_local = [index for index, value in enumerate(active_ids) if value not in provisional]
            new_local_tensor = torch.tensor(new_local, device=cls_feature.device)
            new_values, new_choice = active_scores[:, new_local_tensor].topk(
                plastic_slots, dim=1
            )
            new_selected = new_local_tensor[new_choice]
            old_slots = min(topk - plastic_slots, len(old_local))
            parts = [new_selected]
            value_parts = [new_values]
            if old_slots > 0:
                old_local_tensor = torch.tensor(old_local, device=cls_feature.device)
                old_values, old_choice = active_scores[:, old_local_tensor].topk(
                    old_slots, dim=1
                )
                parts.append(old_local_tensor[old_choice])
                value_parts.append(old_values)
            remaining = topk - sum(part.size(1) for part in parts)
            if remaining > 0:
                chosen_mask = torch.zeros_like(active_scores, dtype=torch.bool)
                for part in parts:
                    chosen_mask.scatter_(1, part, True)
                fill_scores = active_scores.masked_fill(chosen_mask, float("-inf"))
                fill_values, fill = fill_scores.topk(remaining, dim=1)
                parts.append(fill)
                value_parts.append(fill_values)
            local_selected = torch.cat(parts, dim=1)
            values = torch.cat(value_parts, dim=1)
        else:
            values, local_selected = active_scores.topk(topk, dim=1)

        selected = active_id_tensor[local_selected]
        if self.gate_mode in {"compact_cell", "owned_function", "associative_read"} and plastic_slots == 0:
            thresholds = torch.stack(
                [self.experts[index].support_threshold for index in active_ids]
            ).to(values)
            chosen_thresholds = thresholds[local_selected]
            support = values >= chosen_thresholds
            # Always retain the nearest cell as a safe total-function fallback.
            support[:, 0] = True
            # Non-renormalized unit weights are append-stable: adding a new cell
            # cannot change any historical cell's contribution outside overlap.
            weights = support.to(values.dtype)
        else:
            weights = float(topk) * torch.softmax(values / float(temperature), dim=1)
        scores = cls_feature.new_full(
            (cls_feature.size(0), len(self.experts)), float("-inf")
        )
        scores[:, active_id_tensor] = active_scores
        return selected, weights, scores

    def dense_new_responsibility(
        self,
        cls_feature,
        new_expert_ids,
        temperature=0.5,
    ):
        """Soft mass assigned to provisional experts on stored stable anchors."""
        active_ids = self.active_expert_ids()
        if not active_ids:
            return cls_feature.new_zeros(cls_feature.size(0))
        scores = self.response_scores(cls_feature, active_only=True)
        probability = torch.softmax(scores / float(temperature), dim=1)
        local = [
            index for index, value in enumerate(active_ids)
            if int(value) in set(int(item) for item in new_expert_ids)
        ]
        if not local:
            return cls_feature.new_zeros(cls_feature.size(0))
        return probability[:, local].sum(dim=1)

    def mixed_delta(self, hidden, block_index, projection, selected, weights):
        if projection not in self.PROJECTIONS:
            raise ValueError("projection must be q or v")
        if selected.ndim != 2 or weights.shape != selected.shape:
            raise ValueError("selected and weights must be [batch, topk]")
        if hidden.ndim != 3 or hidden.size(0) != selected.size(0):
            raise ValueError("hidden must be [batch, tokens, dim]")
        projection_index = self.PROJECTIONS[projection]
        all_a = torch.stack(
            [expert.lora_A[int(block_index), projection_index] for expert in self.experts]
        )
        all_b = torch.stack(
            [expert.lora_B[int(block_index), projection_index] for expert in self.experts]
        )
        selected_a = all_a[selected]
        selected_b = all_b[selected]
        activation = torch.einsum("bnd,bkd->bnk", hidden, selected_a)
        return torch.einsum("bnk,bkd,bk->bnd", activation, selected_b, weights)
