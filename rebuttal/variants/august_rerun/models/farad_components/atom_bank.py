from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AtomCapsule(nn.Module):
    """One routing key and rank-one Q/V values across a suffix."""

    def __init__(self, depth, dim, query_dim, key=None, owner_task=-1):
        super().__init__()
        self.depth, self.dim = int(depth), int(dim)
        if key is None:
            key = F.normalize(torch.randn(int(query_dim)), dim=0)
        key = torch.as_tensor(key).float()
        if key.shape != (int(query_dim),):
            raise ValueError("atom key has an unexpected shape")
        self.key = nn.Parameter(key.clone())
        self.lora_A = nn.Parameter(torch.empty(self.depth, 2, self.dim))
        self.lora_B = nn.Parameter(torch.zeros(self.depth, 2, self.dim))
        self.register_buffer("owner_task", torch.tensor(int(owner_task), dtype=torch.long))
        self.register_buffer("active", torch.tensor(True, dtype=torch.bool))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    @torch.no_grad()
    def project_key_to_unit_ball_(self):
        norm = self.key.norm().clamp_min(1.0)
        self.key.div_(norm)


class AtomBank(nn.Module):
    """Append-only bank with one routing decision shared by all suffix blocks."""

    PROJECTIONS = {"q": 0, "v": 1}

    def __init__(self, depth=6, dim=768, query_dim=128):
        super().__init__()
        self.depth, self.dim, self.query_dim = int(depth), int(dim), int(query_dim)
        self.atoms = nn.ModuleList()

    def append_atoms(self, count, keys=None, owner_task=-1):
        count = int(count)
        if count <= 0:
            raise ValueError("at least one atom must be appended")
        if keys is not None and tuple(keys.shape) != (count, self.query_dim):
            raise ValueError("keys must have shape [count, query_dim]")
        start = len(self.atoms)
        for offset in range(count):
            key = None if keys is None else keys[offset]
            self.atoms.append(
                AtomCapsule(
                    self.depth,
                    self.dim,
                    self.query_dim,
                    key,
                    owner_task=owner_task,
                )
            )
        return list(range(start, len(self.atoms)))

    def freeze_before(self, atom_id):
        for index, atom in enumerate(self.atoms):
            requires_grad = index >= int(atom_id)
            for parameter in atom.parameters():
                parameter.requires_grad_(requires_grad)

    def active_atom_ids(self):
        return [
            index
            for index, atom in enumerate(self.atoms)
            if bool(atom.active.item())
        ]

    def key_tensor(self, active_only=False):
        if not self.atoms:
            raise RuntimeError("cannot route through an empty atom bank")
        atom_ids = self.active_atom_ids() if active_only else list(range(len(self.atoms)))
        if not atom_ids:
            raise RuntimeError("cannot route through an atom bank with no active atoms")
        return torch.stack([self.atoms[index].key for index in atom_ids], dim=0)

    @torch.no_grad()
    def set_active_(self, atom_ids, active):
        for atom_id in atom_ids:
            self.atoms[int(atom_id)].active.fill_(bool(active))

    def owner_tensor(self):
        if not self.atoms:
            return torch.empty(0, dtype=torch.long)
        return torch.stack([atom.owner_task for atom in self.atoms], dim=0)

    def route(self, query, topk, temperature=0.1):
        active_ids = self.active_atom_ids()
        topk = min(int(topk), len(active_ids))
        if topk <= 0 or float(temperature) <= 0.0:
            raise ValueError("topk and temperature must be positive")
        # Keys live in the unit ball, rather than on the unit sphere.  Do not
        # normalize them again here: the append-stability contract constrains
        # this exact q^T k score, so normalizing after projection would create
        # a surrogate mismatch between the protected and deployed gates.
        keys = self.key_tensor(active_only=True)
        active_scores = F.normalize(query, dim=-1) @ keys.transpose(0, 1)
        values, local_selected = active_scores.topk(topk, dim=1)
        active_id_tensor = torch.tensor(
            active_ids,
            device=query.device,
            dtype=torch.long,
        )
        selected = active_id_tensor[local_selected]
        weights = float(topk) * torch.softmax(values / float(temperature), dim=1)
        scores = query.new_full((query.size(0), len(self.atoms)), float("-inf"))
        scores[:, active_id_tensor] = active_scores
        return selected, weights, scores

    def mixed_delta(self, hidden, block_index, projection, selected, weights):
        """Compute selected rank-one corrections without materializing dense BA."""
        if projection not in self.PROJECTIONS:
            raise ValueError("projection must be q or v")
        if selected.ndim != 2 or weights.shape != selected.shape:
            raise ValueError("selected and weights must both be [batch, topk]")
        if hidden.ndim != 3 or hidden.size(0) != selected.size(0):
            raise ValueError("hidden must be [batch, tokens, dim]")
        block_index = int(block_index)
        projection_index = self.PROJECTIONS[projection]
        all_a = torch.stack(
            [atom.lora_A[block_index, projection_index] for atom in self.atoms], dim=0
        )
        all_b = torch.stack(
            [atom.lora_B[block_index, projection_index] for atom in self.atoms], dim=0
        )
        selected_a = all_a[selected]
        selected_b = all_b[selected]
        activation = torch.einsum("bnd,bkd->bnk", hidden, selected_a)
        return torch.einsum(
            "bnk,bkd,bk->bnd", activation, selected_b, weights
        )
