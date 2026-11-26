"""Independent network wrapper for unified additive GE-SIER."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vit_unified_ge_sier import UnifiedGESIERBackbone


class UnifiedCosineClassBlock(nn.Module):
    def __init__(self, classes, dim=768):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(int(classes), int(dim)))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, features):
        return F.linear(
            F.normalize(features, dim=-1),
            F.normalize(self.weight, dim=-1),
        )


class UnifiedGESIERNet(nn.Module):
    """One globally executed adapter and one task-agnostic cosine classifier."""

    def __init__(self, args):
        super().__init__()
        self.init_cls = int(args["init_cls"])
        self.increment = int(args["increment"])
        self._cur_task = -1
        self._device = args["device"][0]
        self.feature_dim = 768
        self.logit_scale = float(args.get("unified_ge_logit_scale", 10.0))
        self.backbone = UnifiedGESIERBackbone(
            variant=args["load"],
            pretrained=bool(args.get("pretrained", True)),
            sessions=int(args["sessions"]),
            rank=int(args.get("rank", 10)),
            scale=float(args.get("unified_ge_lora_scale", 1.0)),
            sketch_rank=int(args.get("unified_ge_sketch_rank", 64)),
            token_mode=str(args.get("unified_ge_token_mode", "cls_mean")),
            merge_mode=str(args.get("unified_ge_merge_mode", "dense_base")),
        )
        self.classifier_blocks = nn.ModuleList()

    def update_fc(self, nb_classes):
        del nb_classes
        self._cur_task += 1
        classes = self.init_cls if self._cur_task == 0 else self.increment
        self.classifier_blocks.append(UnifiedCosineClassBlock(classes, self.feature_dim))

    def classifier_logits(self, features):
        if not self.classifier_blocks:
            raise RuntimeError("unified classifier has no class blocks")
        return torch.cat(
            [head(features) for head in self.classifier_blocks], dim=1
        ) * self.logit_scale

    def forward(self, images, return_observations=False):
        output = self.backbone.forward_features(
            images, return_observations=bool(return_observations)
        )
        if return_observations:
            features, observations = output
            return {
                "features": features,
                "logits": self.classifier_logits(features),
                "observations": observations,
            }
        features = output
        return {"features": features, "logits": self.classifier_logits(features)}

    def interface(self, images):
        return self.forward(images, return_observations=False)["logits"]

    @torch.no_grad()
    def begin_task(
        self,
        observations,
        mode,
        candidate_rank,
        ridge,
        seed,
        row_norm,
        current_risk_observations=None,
    ):
        return self.backbone.begin_task(
            observations,
            mode=mode,
            candidate_rank=candidate_rank,
            ridge=ridge,
            seed=seed,
            row_norm=row_norm,
            current_risk_observations=current_risk_observations,
        )

    @torch.no_grad()
    def commit_current_task(self):
        return self.backbone.commit_current()

    def freeze_for_current_task(self):
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.backbone.freeze_for_current_task()
        if not self.classifier_blocks:
            raise RuntimeError("cannot train before creating a classifier block")
        for parameter in self.classifier_blocks[-1].parameters():
            parameter.requires_grad_(True)

    def freeze_current_task(self):
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update_historical_sketch(self, observations, task, seed):
        return self.backbone.update_historical_sketch(observations, task=task, seed=seed)

    @torch.no_grad()
    def update_functional_sketches(
        self,
        risk_observations,
        gradient_observations,
        task,
        seed,
    ):
        return self.backbone.update_functional_sketches(
            risk_observations,
            gradient_observations,
            task=task,
            seed=seed,
        )

    def inference_block_equivalents(self, task=None):
        del task
        return 12

    def residual_block_equivalents(self, task=None):
        del task
        return 0

    def effective_residual_count(self, task=None):
        del task
        return 0
