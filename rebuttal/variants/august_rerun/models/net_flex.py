"""Network wrapper for task-free Functional LoRA Experts (FLEX)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vit_flex import FLEXVisionTransformer


class CosineClassBlock(nn.Module):
    def __init__(self, classes, dim=768):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(int(classes), int(dim)))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, features):
        return F.linear(F.normalize(features, dim=-1), F.normalize(self.weight, dim=-1))


class FLEXNet(nn.Module):
    """One global classifier over one dynamically composed Transformer path."""

    single_path_sparse_suffix_composition = True

    def __init__(self, args):
        super().__init__()
        self.init_cls = int(args["init_cls"])
        self.increment = int(args["increment"])
        self._cur_task = -1
        self._device = args["device"][0]
        self.feature_dim = 768
        self.logit_scale = float(args.get("flex_logit_scale", 10.0))
        self.provisional_count = int(args.get("flex_provisional_experts", 6))
        self.backbone = FLEXVisionTransformer(
            variant=args["load"],
            pretrained=bool(args.get("pretrained", True)),
            sessions=int(args["sessions"]),
            split=int(args.get("flex_split", 6)),
            topk=int(args.get("flex_topk", 6)),
            temperature=float(args.get("flex_temperature", 0.05)),
            budget_temperature=float(args.get("flex_budget_temperature", 0.1)),
            response_scale=float(args.get("flex_response_scale", 1.0)),
            gate_mode=str(args.get("flex_gate_mode", "self_addressed")),
        )
        self.classifier_blocks = nn.ModuleList()

    @property
    def expert_bank(self):
        return self.backbone.expert_bank

    def update_fc(self, nb_classes):
        del nb_classes
        self._cur_task += 1
        class_count = self.init_cls if self._cur_task == 0 else self.increment
        self.classifier_blocks.append(CosineClassBlock(class_count, self.feature_dim))

    def classifier_logits(self, features):
        if not self.classifier_blocks:
            raise RuntimeError("FLEX classifier has no class blocks")
        logits = torch.cat([head(features) for head in self.classifier_blocks], dim=1)
        return logits * self.logit_scale

    def forward(self, images, plastic_slots=0, dense_route=False):
        output = self.backbone(
            images,
            plastic_slots=plastic_slots,
            dense_route=dense_route,
        )
        output["logits"] = self.classifier_logits(output["features"])
        return output

    def interface(self, images):
        return self.forward(images, plastic_slots=0)["logits"]

    def begin_stage(self, routing_centers, support_thresholds=None):
        ids = self.backbone.append_experts(
            int(routing_centers.size(0)),
            created_stage=self._cur_task,
            routing_centers=routing_centers,
            support_thresholds=support_thresholds,
        )
        for expert_id in ids:
            self.expert_bank.experts[int(expert_id)].to(self._device)
        return ids

    def materialize_from_state_dict(self, state_dict):
        """Create dynamic classifier/expert modules before checkpoint loading."""
        if self.classifier_blocks or self.expert_bank.experts:
            raise RuntimeError("FLEX dynamic state can only be materialized once")
        head_indices = sorted(
            {
                int(key.split(".")[1])
                for key in state_dict
                if key.startswith("classifier_blocks.") and key.endswith(".weight")
            }
        )
        for head_index in head_indices:
            weight = state_dict[f"classifier_blocks.{head_index}.weight"]
            self.classifier_blocks.append(CosineClassBlock(weight.size(0), weight.size(1)))
        expert_indices = sorted(
            {
                int(key.split(".")[3])
                for key in state_dict
                if key.startswith("backbone.expert_bank.experts.")
            }
        )
        for expert_index in expert_indices:
            stage_key = f"backbone.expert_bank.experts.{expert_index}.created_stage"
            self.expert_bank.append_experts(
                1,
                created_stage=int(state_dict[stage_key].item()),
            )
        self._cur_task = len(self.classifier_blocks) - 1

    def freeze_for_current_stage(self):
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.expert_bank.freeze_except(self.backbone.provisional_ids)
        for parameter in self.classifier_blocks[-1].parameters():
            parameter.requires_grad_(True)

    def freeze_current_stage(self):
        for expert_id in self.backbone.provisional_ids:
            for parameter in self.expert_bank.experts[int(expert_id)].parameters():
                parameter.requires_grad_(False)
        for parameter in self.classifier_blocks[-1].parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def initialize_current_classifier(self, prototypes):
        prototypes = F.normalize(torch.as_tensor(prototypes).float(), dim=-1)
        expected = self.classifier_blocks[-1].weight.shape
        if tuple(prototypes.shape) != tuple(expected):
            raise ValueError("classifier prototype shape mismatch")
        self.classifier_blocks[-1].weight.copy_(
            prototypes.to(self.classifier_blocks[-1].weight)
        )

    @torch.no_grad()
    def deactivate_experts(self, expert_ids):
        self.expert_bank.set_active_(expert_ids, False)

    @torch.no_grad()
    def activate_experts(self, expert_ids):
        self.expert_bank.set_active_(expert_ids, True)

    def active_expert_count(self):
        return len(self.expert_bank.active_expert_ids())

    def total_expert_count(self):
        return len(self.expert_bank.experts)

    def effective_residual_count(self, task=None):
        del task
        return min(self.backbone.topk, self.active_expert_count())

    def residual_block_equivalents(self, task=None):
        del task
        return self.backbone.depth - self.backbone.split

    def inference_block_equivalents(self, task=None):
        del task
        return self.backbone.depth
