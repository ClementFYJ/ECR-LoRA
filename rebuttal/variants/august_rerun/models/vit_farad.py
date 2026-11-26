"""Single-trajectory ViT backbone for FARAD.

FARAD deliberately reuses the repository's pretrained ViT loader, but it does
not instantiate an ECR Core or task Residual bank.  A frozen six-block prefix
produces the exact routing query.  Selected rank-one atom values are then added
to Q/V before each suffix attention softmax, so the nonlinear suffix executes
once regardless of the number of stored atoms.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.farad_components import AtomBank, RoutingContractBank, StableQuery
from models.vit_ecrlora import _create_vision_transformer


class FARADVisionTransformer(nn.Module):
    """Frozen ViT with a directly routed rank-one atom dictionary."""

    def __init__(
        self,
        variant="vit_base_patch16_224_in21k",
        pretrained=True,
        sessions=20,
        split=6,
        query_dim=128,
        topk=6,
        temperature=0.1,
        query_seed=1729,
        max_contracts=4096,
    ):
        super().__init__()
        self.dim = 768
        self.depth = 12
        self.split = int(split)
        if not 0 < self.split < self.depth:
            raise ValueError("FARAD split must lie strictly inside the ViT")
        self.topk = int(topk)
        self.temperature = float(temperature)
        if self.topk <= 0 or self.temperature <= 0.0:
            raise ValueError("FARAD topk and temperature must be positive")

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

        suffix_depth = self.depth - self.split
        self.query = StableQuery(self.dim, int(query_dim), seed=int(query_seed))
        self.atom_bank = AtomBank(
            depth=suffix_depth,
            dim=self.dim,
            query_dim=int(query_dim),
        )
        self.contracts = RoutingContractBank(
            query_dim=int(query_dim),
            topk=self.topk,
            max_contracts=int(max_contracts),
        )
        self.new_atom_ids = []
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

    def query_from_prefix(self, prefix_tokens):
        return self.query(prefix_tokens[:, 0, :])

    def extract_query(self, images):
        return self.query_from_prefix(self.forward_prefix_tokens(images))

    def _forced_new_route(self, query):
        """Route through at least one new atom during early-task warm-up."""
        selected, weights, scores = self.atom_bank.route(
            query,
            self.topk,
            temperature=self.temperature,
        )
        active_new = [
            atom_id
            for atom_id in self.new_atom_ids
            if bool(self.atom_bank.atoms[int(atom_id)].active.item())
        ]
        if not active_new or selected.size(1) <= 0:
            return selected, weights, scores

        new_ids = torch.tensor(active_new, device=query.device, dtype=torch.long)
        forced = new_ids[scores[:, new_ids].argmax(dim=1)].view(-1, 1)
        topk = int(selected.size(1))
        if topk == 1:
            forced_selected = forced
        else:
            masked = scores.clone()
            masked.scatter_(1, forced, float("-inf"))
            remaining = masked.topk(topk - 1, dim=1).indices
            forced_selected = torch.cat((forced, remaining), dim=1)
        values = scores.gather(1, forced_selected)
        forced_weights = float(topk) * torch.softmax(
            values / self.temperature,
            dim=1,
        )
        return forced_selected, forced_weights, scores

    def route(self, query, force_new=False):
        if force_new:
            return self._forced_new_route(query)
        return self.atom_bank.route(
            query,
            self.topk,
            temperature=self.temperature,
        )

    def route_owner(self, query, owner_task):
        owner_task = int(owner_task)
        owner_ids = [
            atom_id
            for atom_id in self.atom_bank.active_atom_ids()
            if int(self.atom_bank.atoms[atom_id].owner_task.item()) == owner_task
        ]
        if not owner_ids:
            raise RuntimeError("the requested owner has no active FARAD atoms")
        owner_ids_tensor = torch.tensor(owner_ids, device=query.device, dtype=torch.long)
        keys = self.atom_bank.key_tensor()[owner_ids_tensor]
        owner_scores = F.normalize(query, dim=-1) @ keys.transpose(0, 1)
        topk = min(self.topk, len(owner_ids))
        values, local_ids = owner_scores.topk(topk, dim=1)
        selected = owner_ids_tensor[local_ids]
        weights = float(topk) * torch.softmax(values / self.temperature, dim=1)
        scores = query.new_full((query.size(0), len(self.atom_bank.atoms)), float("-inf"))
        scores[:, owner_ids_tensor] = owner_scores
        return selected, weights, scores

    def _forward_suffix_block(
        self,
        tokens,
        absolute_block_index,
        selected,
        weights,
    ):
        block = self.backbone.blocks[int(absolute_block_index)]
        hidden = block.norm1(tokens)
        batch_size, seq_len, channels = hidden.shape
        qkv = block.attn.qkv(hidden)
        q, k, v = qkv.chunk(3, dim=-1)
        relative_index = int(absolute_block_index) - self.split
        q = q + self.atom_bank.mixed_delta(
            hidden,
            relative_index,
            "q",
            selected,
            weights,
        )
        v = v + self.atom_bank.mixed_delta(
            hidden,
            relative_index,
            "v",
            selected,
            weights,
        )
        attention = block.attn._attention_output(
            q,
            k,
            v,
            batch_size,
            seq_len,
            channels,
        )
        tokens = tokens + block.drop_path1(block.ls1(attention))
        tokens = tokens + block.drop_path2(block.ls2(block.mlp(block.norm2(tokens))))
        return tokens

    def forward_from_prefix(
        self,
        prefix_tokens,
        query,
        force_new=False,
        owner_task=None,
    ):
        if owner_task is None:
            selected, weights, scores = self.route(query, force_new=force_new)
        else:
            selected, weights, scores = self.route_owner(query, owner_task)
        tokens = prefix_tokens
        # This counter is incremented once per sample batch, not once per atom.
        self._suffix_forward_calls += 1
        for block_index in range(self.split, self.depth):
            tokens = self._forward_suffix_block(
                tokens,
                block_index,
                selected,
                weights,
            )
        tokens = self.backbone.norm(tokens)
        return tokens[:, 0, :], selected, weights, scores

    def forward(self, images, force_new=False):
        prefix = self.forward_prefix_tokens(images)
        query = self.query_from_prefix(prefix)
        features, selected, weights, scores = self.forward_from_prefix(
            prefix,
            query,
            force_new=force_new,
        )
        return {
            "features": features,
            "query": query,
            "selected": selected,
            "weights": weights,
            "scores": scores,
        }

    def forward_owner(self, images, owner_task):
        prefix = self.forward_prefix_tokens(images)
        query = self.query_from_prefix(prefix)
        features, selected, weights, scores = self.forward_from_prefix(
            prefix,
            query,
            owner_task=int(owner_task),
        )
        return {
            "features": features,
            "query": query,
            "selected": selected,
            "weights": weights,
            "scores": scores,
        }

    def append_atoms(self, count, keys, owner_task):
        self.new_atom_ids = self.atom_bank.append_atoms(
            count,
            keys=keys,
            owner_task=owner_task,
        )
        self.atom_bank.freeze_before(self.new_atom_ids[0])
        return list(self.new_atom_ids)

    @torch.no_grad()
    def project_new_keys_to_unit_ball_(self):
        for atom_id in self.new_atom_ids:
            atom = self.atom_bank.atoms[int(atom_id)]
            if bool(atom.active.item()):
                atom.project_key_to_unit_ball_()

    @torch.no_grad()
    def project_new_keys_(self, margin=0.1, rounds=3, max_anchors=256):
        active = [
            atom_id
            for atom_id in self.new_atom_ids
            if bool(self.atom_bank.atoms[int(atom_id)].active.item())
        ]
        if not active:
            return 0.0
        keys = torch.stack(
            [self.atom_bank.atoms[atom_id].key.detach().clone() for atom_id in active],
            dim=0,
        )
        violation = self.contracts.project_keys_(
            keys,
            margin=float(margin),
            rounds=int(rounds),
            max_anchors=max_anchors,
        )
        for atom_id, key in zip(active, keys):
            self.atom_bank.atoms[atom_id].key.copy_(key)
        return float(violation)

    @torch.no_grad()
    def support_retention(self, contract_limit=None):
        queries, _, old_support, _ = self.contracts.active()
        if contract_limit is not None:
            limit = max(0, min(int(contract_limit), int(queries.size(0))))
            queries = queries[:limit]
            old_support = old_support[:limit]
        if int(queries.size(0)) == 0:
            return {"retention": 1.0, "future_intrusion": 0.0, "count": 0}
        queries = queries.to(next(self.parameters()).device)
        selected, _, _ = self.route(queries, force_new=False)
        old_support = old_support.to(selected)
        retained = []
        intruded = []
        new_ids = set(int(value) for value in self.new_atom_ids)
        for before, after in zip(old_support.tolist(), selected.tolist()):
            before_set = set(int(value) for value in before if int(value) >= 0)
            after_set = set(int(value) for value in after)
            retained.append(len(before_set.intersection(after_set)) / max(1, len(before_set)))
            intruded.append(any(int(value) in new_ids for value in after))
        return {
            "retention": float(sum(retained) / len(retained)),
            "future_intrusion": float(sum(intruded) / len(intruded)),
            "count": int(len(retained)),
        }

    def owner_support(self, selected, task_ids):
        owners = self.atom_bank.owner_tensor().to(selected.device)
        selected_owners = owners[selected]
        return (selected_owners == task_ids.view(-1, 1)).any(dim=1)

    @torch.no_grad()
    def add_class_contract(self, queries, scores, class_id, anchors_per_class=8):
        return self.contracts.add_class(
            queries,
            scores,
            class_id=int(class_id),
            anchors_per_class=int(anchors_per_class),
        )
