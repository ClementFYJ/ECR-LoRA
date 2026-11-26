"""Continual network wrapper for the independent FARAD architecture."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vit_farad import FARADVisionTransformer


class CosineClassBlock(nn.Module):
    """A frozen-after-task classifier block in one shared feature space."""

    def __init__(self, classes, dim=768):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(int(classes), int(dim)))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, features):
        return F.linear(F.normalize(features, dim=-1), F.normalize(self.weight, dim=-1))


class FARADNet(nn.Module):
    """Global classifier over a single FARAD-routed ViT trajectory."""

    def __init__(self, args):
        super().__init__()
        self.init_cls = int(args["init_cls"])
        self.increment = int(args["increment"])
        self._cur_task = -1
        self._device = args["device"][0]
        self.feature_dim = 768
        self.logit_scale = float(args.get("farad_logit_scale", 10.0))
        self.atoms_per_task = int(args.get("farad_atoms_per_task", 6))
        self.backbone = FARADVisionTransformer(
            variant=args["load"],
            pretrained=bool(args.get("pretrained", True)),
            sessions=int(args["sessions"]),
            split=int(args.get("farad_split", 6)),
            query_dim=int(args.get("farad_query_dim", 128)),
            topk=int(args.get("farad_topk", 6)),
            temperature=float(args.get("farad_temperature", 0.1)),
            query_seed=int(args.get("farad_query_seed", 1729)),
            max_contracts=int(args.get("farad_max_contracts", 4096)),
        )
        self.classifier_blocks = nn.ModuleList()

    @property
    def atom_bank(self):
        return self.backbone.atom_bank

    @property
    def contracts(self):
        return self.backbone.contracts

    def update_fc(self, nb_classes):
        del nb_classes
        self._cur_task += 1
        class_count = self.init_cls if self._cur_task == 0 else self.increment
        self.classifier_blocks.append(CosineClassBlock(class_count, self.feature_dim))

    def classifier_logits(self, features):
        if not self.classifier_blocks:
            raise RuntimeError("FARAD classifier has no class blocks")
        logits = torch.cat(
            [head(features) for head in self.classifier_blocks],
            dim=1,
        )
        return logits * self.logit_scale

    def forward(self, images, force_new=False):
        output = self.backbone(images, force_new=force_new)
        output["logits"] = self.classifier_logits(output["features"])
        return output

    def interface(self, images):
        return self.forward(images, force_new=False)["logits"]

    def forward_owner(self, images, owner_task):
        output = self.backbone.forward_owner(images, owner_task=owner_task)
        output["logits"] = self.classifier_logits(output["features"])
        return output

    def materialize_from_state_dict(self, state_dict):
        """Create dynamic atom/head modules before loading a FARAD checkpoint."""
        if self.classifier_blocks or self.atom_bank.atoms:
            raise RuntimeError("FARAD dynamic state can only be materialized once")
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
        atom_indices = sorted(
            {
                int(key.split(".")[3])
                for key in state_dict
                if key.startswith("backbone.atom_bank.atoms.")
            }
        )
        for atom_index in atom_indices:
            owner_key = f"backbone.atom_bank.atoms.{atom_index}.owner_task"
            owner_task = int(state_dict[owner_key].item())
            self.atom_bank.append_atoms(1, owner_task=owner_task)
        self._cur_task = len(self.classifier_blocks) - 1

    @torch.no_grad()
    def initialize_current_classifier(self, prototypes):
        prototypes = F.normalize(torch.as_tensor(prototypes).float(), dim=-1)
        expected = self.classifier_blocks[-1].weight.shape
        if tuple(prototypes.shape) != tuple(expected):
            raise ValueError("classifier prototype shape mismatch")
        self.classifier_blocks[-1].weight.copy_(
            prototypes.to(self.classifier_blocks[-1].weight)
        )

    def begin_task(self, keys):
        atom_ids = self.backbone.append_atoms(
            self.atoms_per_task,
            keys=keys,
            owner_task=self._cur_task,
        )
        for atom_id in atom_ids:
            self.atom_bank.atoms[int(atom_id)].to(self._device)
        return atom_ids

    def freeze_for_current_task(self):
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for atom_id in self.backbone.new_atom_ids:
            atom = self.atom_bank.atoms[int(atom_id)]
            if bool(atom.active.item()):
                for parameter in atom.parameters():
                    parameter.requires_grad_(True)
        for parameter in self.classifier_blocks[-1].parameters():
            parameter.requires_grad_(True)

    def freeze_current_task(self):
        for atom_id in self.backbone.new_atom_ids:
            for parameter in self.atom_bank.atoms[int(atom_id)].parameters():
                parameter.requires_grad_(False)
        for parameter in self.classifier_blocks[-1].parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def deactivate_atoms(self, atom_ids):
        self.atom_bank.set_active_(atom_ids, False)

    @torch.no_grad()
    def activate_atoms(self, atom_ids):
        self.atom_bank.set_active_(atom_ids, True)

    def active_atom_count(self):
        return len(self.atom_bank.active_atom_ids())

    def total_atom_count(self):
        return len(self.atom_bank.atoms)

    def inference_block_equivalents(self, task=None):
        del task
        return 12

    def residual_block_equivalents(self, task=None):
        del task
        return 6

    def effective_residual_count(self, task=None):
        del task
        return self.active_atom_count()
