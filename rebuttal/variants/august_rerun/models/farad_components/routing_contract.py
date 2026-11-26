from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RoutingContractBank(nn.Module):
    """Compact anchors that constrain future keys in the exact gate space."""

    def __init__(self, query_dim=128, topk=6, max_contracts=4096):
        super().__init__()
        self.query_dim, self.topk = int(query_dim), int(topk)
        self.max_contracts = int(max_contracts)
        self.register_buffer("queries", torch.zeros(max_contracts, query_dim))
        self.register_buffer("thresholds", torch.zeros(max_contracts))
        self.register_buffer(
            "support_ids", torch.full((max_contracts, topk), -1, dtype=torch.long)
        )
        self.register_buffer("class_ids", torch.full((max_contracts,), -1, dtype=torch.long))
        self.register_buffer("size", torch.zeros((), dtype=torch.long))

    @staticmethod
    def _kcenter_indices(queries, count):
        count = min(int(count), int(queries.size(0)))
        if count <= 0:
            return []
        center = F.normalize(queries.mean(dim=0, keepdim=True), dim=-1)
        distance = 1.0 - queries @ center.transpose(0, 1).squeeze(1)
        selected = [int(distance.argmin().item())]
        minimum = 1.0 - queries @ queries[selected[0]]
        while len(selected) < count:
            next_index = int(minimum.argmax().item())
            selected.append(next_index)
            minimum = torch.minimum(minimum, 1.0 - queries @ queries[next_index])
        return selected

    @torch.no_grad()
    def add_class(self, queries, atom_scores, class_id, anchors_per_class=8):
        queries = F.normalize(torch.as_tensor(queries).float(), dim=-1)
        scores = torch.as_tensor(atom_scores).float()
        if queries.ndim != 2 or queries.size(1) != self.query_dim:
            raise ValueError("queries must be [samples, query_dim]")
        if scores.ndim != 2 or scores.size(0) != queries.size(0):
            raise ValueError("atom scores must align with queries")
        if scores.size(1) < self.topk:
            raise ValueError("the bank has fewer atoms than contract topk")
        values, ids = scores.topk(min(self.topk + 1, scores.size(1)), dim=1)
        threshold = values[:, self.topk - 1]
        if values.size(1) > self.topk:
            margin = threshold - values[:, self.topk]
        else:
            margin = torch.full_like(threshold, float("inf"))
        coverage_count = int(anchors_per_class) // 2
        chosen = self._kcenter_indices(queries, coverage_count)
        for index in margin.argsort().tolist():
            if index not in chosen:
                chosen.append(int(index))
            if len(chosen) >= min(int(anchors_per_class), int(queries.size(0))):
                break
        start = int(self.size.item())
        end = start + len(chosen)
        if end > self.max_contracts:
            raise RuntimeError("routing contract capacity exceeded")
        index = torch.tensor(chosen, device=queries.device, dtype=torch.long)
        self.queries[start:end].copy_(queries[index].to(self.queries))
        self.thresholds[start:end].copy_(threshold[index].to(self.thresholds))
        self.support_ids[start:end].copy_(ids[index, : self.topk].to(self.support_ids))
        self.class_ids[start:end] = int(class_id)
        self.size.fill_(end)
        return chosen

    def active(self):
        count = int(self.size.item())
        return (
            self.queries[:count],
            self.thresholds[:count],
            self.support_ids[:count],
            self.class_ids[:count],
        )

    @torch.no_grad()
    def project_keys_(self, keys, margin=0.1, rounds=3, max_anchors=None):
        queries, thresholds, _, _ = self.active()
        if not int(queries.size(0)):
            keys.div_(keys.norm(dim=1, keepdim=True).clamp_min(1.0))
            return 0.0
        queries = queries.to(keys)
        bounds = thresholds.to(keys) - float(margin)
        if max_anchors is not None and queries.size(0) > int(max_anchors):
            violation = queries @ keys.transpose(0, 1) - bounds[:, None]
            hardest = violation.max(dim=1).values.topk(int(max_anchors)).indices
            queries, bounds = queries[hardest], bounds[hardest]
        for _ in range(int(rounds)):
            for query, bound in zip(queries, bounds):
                violation = keys @ query - bound
                # Clamp instead of branching through ``.item()``.  The latter
                # forces a GPU synchronization for every anchor and makes the
                # projected optimizer prohibitively slow as contracts grow.
                keys.sub_(
                    violation.clamp_min(0.0)[:, None]
                    * query[None, :]
                    / query.square().sum().clamp_min(1.0e-12)
                )
            keys.div_(keys.norm(dim=1, keepdim=True).clamp_min(1.0))
        return self.max_violation(keys, margin=margin)

    @torch.no_grad()
    def max_violation(self, keys, margin=0.1):
        queries, thresholds, _, _ = self.active()
        if not int(queries.size(0)):
            return 0.0
        violation = queries.to(keys) @ keys.transpose(0, 1) - (
            thresholds.to(keys) - float(margin)
        )[:, None]
        return float(violation.max().clamp_min(0.0).item())
