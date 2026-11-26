"""Merge-Time Drift Compensation + Prototype-anchored Feature Alignment.

Two separate classes, sharing only the underlying prototype bank as data.

1. ``MTDCBank``   — pure prototype maintenance + drift compensation.
   No loss; no training-time hooks. Called only at task boundaries.

2. ``ProtoFA``    — supervised contrastive loss using the bank.
   Owns the lambda / temperature / warmup schedule.
   Reads (does not mutate) the bank.

A third utility, ``router_hit_at_k``, evaluates whether prototype-based
task selection picks the true task in the top-k — used both as a logged
metric and as a diagnostic for whether drift compensation actually
improves router quality.
"""

import torch
import torch.nn.functional as F


# ============================================================
# MTDCBank — drift compensation only (no loss)
# ============================================================

class MTDCBank:
    def __init__(
        self,
        enabled=False,
        anchor_count=256,
        drift_temperature=0.1,
        transport_mode="translation",
        ldc_ridge=1.0,
        ldc_rank=64,
        ldc_beta=1.0,
        sg_beta=0.5,
        stable_basis_dim=128,
        svd_score_alpha=0.0,
    ):
        self.enabled = bool(enabled)
        self.anchor_count = int(anchor_count)
        self.drift_temperature = float(drift_temperature)
        self.transport_mode = str(transport_mode).lower()
        self.ldc_ridge = float(ldc_ridge)
        self.ldc_rank = int(ldc_rank)
        self.ldc_beta = float(ldc_beta)
        self.sg_beta = float(sg_beta)
        self.stable_basis_dim = int(stable_basis_dim)
        self.svd_score_alpha = float(svd_score_alpha)

        # data state
        self.bank = {}              # {int class_id: cpu Tensor(d,)}
        self.class_to_task = {}     # {int class_id: int task_id}
        self.stable_basis = None    # cpu Tensor(d, k), post-merge retained basis

        # transient (between collect_pre_merge_anchors and apply_drift_after_merge)
        self._anchor_x = None       # cpu Tensor(N, C, H, W)
        self._anchor_f_old = None   # cpu Tensor(N, d)
        self._basis_pre = None      # cpu Tensor(d, k)

    # ---------- pre-merge anchor caching ----------
    @torch.no_grad()
    def collect_pre_merge_anchors(self, encode_fn, loader, device, anchor_count=None, basis_fn=None):
        if not self.enabled:
            return
        n_target = int(anchor_count or self.anchor_count)
        xs, fs = [], []
        cnt = 0
        for batch in loader:
            if cnt >= n_target:
                break
            x = batch[1].to(device)
            f = encode_fn(x)
            take = min(x.size(0), n_target - cnt)
            xs.append(x[:take].detach().cpu())
            fs.append(f[:take].detach().cpu())
            cnt += take
        if xs:
            self._anchor_x = torch.cat(xs, dim=0)
            self._anchor_f_old = torch.cat(fs, dim=0)
            basis = basis_fn() if basis_fn is not None else None
            self._basis_pre = None if basis is None else basis.detach().float().cpu()

    @torch.no_grad()
    def _identity_regularized_map(self, x_old, x_new, ridge):
        """Closed-form row-vector map: x_old @ W + b ~= x_new."""
        d = int(x_old.size(1))
        ridge = float(max(ridge, 1e-8))
        eye = torch.eye(d, device=x_old.device, dtype=x_old.dtype)
        mean_old = x_old.mean(dim=0, keepdim=True)
        mean_new = x_new.mean(dim=0, keepdim=True)
        xc = x_old - mean_old
        yc = x_new - mean_new
        lhs = xc.t() @ xc + ridge * eye
        rhs = xc.t() @ yc + ridge * eye
        try:
            transform = torch.linalg.solve(lhs, rhs)
        except RuntimeError:
            transform = torch.linalg.pinv(lhs) @ rhs
        bias = (mean_new - mean_old @ transform).squeeze(0)
        return transform, bias

    @torch.no_grad()
    def _apply_linear_map(self, values, transform, bias, beta=1.0, rank=-1):
        beta = float(max(0.0, min(1.0, beta)))
        if beta <= 0.0:
            return values
        d = int(values.size(1))
        rank = int(rank)
        if rank > 0 and rank < d:
            eye = torch.eye(d, device=values.device, dtype=values.dtype)
            residual = transform - eye
            try:
                u, s, vh = torch.linalg.svd(residual, full_matrices=False)
                r = min(rank, int(s.numel()))
                transported = values + ((values @ u[:, :r]) * s[:r]) @ vh[:r, :] + bias.view(1, -1)
            except RuntimeError:
                transported = values @ transform + bias.view(1, -1)
        else:
            transported = values @ transform + bias.view(1, -1)
        return values * (1.0 - beta) + transported * beta

    @torch.no_grad()
    def _apply_translation_drift(self, f_old, f_new, device):
        delta = (f_new - f_old).detach()
        f_old_norm = F.normalize(f_old, dim=1)
        temp = max(self.drift_temperature, 1e-6)
        updated = 0
        drift_mag_sum = 0.0
        for class_id, mu in list(self.bank.items()):
            mu_dev = mu.to(device)
            mu_norm = F.normalize(mu_dev.unsqueeze(0), dim=1).squeeze(0)
            sims = f_old_norm @ mu_norm
            w = F.softmax(sims / temp, dim=0)
            drift_c = (w.unsqueeze(-1) * delta).sum(dim=0)
            new_mu = mu_dev + drift_c
            self.bank[int(class_id)] = new_mu.detach().cpu()
            updated += 1
            drift_mag_sum += float(drift_c.norm().item())
        return {
            "updated": updated,
            "mean_drift_norm": drift_mag_sum / max(1, updated),
        }

    @torch.no_grad()
    def _apply_ldc(self, f_old, f_new, device):
        classes = sorted(self.bank.keys())
        if not classes:
            return {"updated": 0, "mean_drift_norm": 0.0}
        transform, bias = self._identity_regularized_map(
            f_old.float(), f_new.float(), self.ldc_ridge
        )
        values = torch.stack([self.bank[c] for c in classes], dim=0).to(device=device, dtype=torch.float32)
        transported = self._apply_linear_map(
            values, transform, bias, beta=self.ldc_beta, rank=self.ldc_rank
        )
        drift = transported - values
        for row, class_id in enumerate(classes):
            self.bank[int(class_id)] = transported[row].detach().cpu()
        return {
            "updated": len(classes),
            "mean_drift_norm": float(drift.norm(p=2, dim=1).mean().item()),
            "ldc_rank": int(self.ldc_rank),
            "ldc_beta": float(self.ldc_beta),
            "ldc_ridge": float(self.ldc_ridge),
        }

    @torch.no_grad()
    def _apply_sg_ldc(self, f_old, f_new, q_pre, q_post, device):
        if q_pre is None or q_post is None:
            stats = self._apply_ldc(f_old, f_new, device)
            stats["fallback"] = "ldc_no_basis"
            return stats
        classes = sorted(self.bank.keys())
        if not classes:
            return {"updated": 0, "mean_drift_norm": 0.0}

        q_pre = q_pre.to(device=device, dtype=torch.float32)
        q_post = q_post.to(device=device, dtype=torch.float32)
        k = min(int(q_pre.size(1)), int(q_post.size(1)), int(self.stable_basis_dim))
        if k <= 0:
            stats = self._apply_ldc(f_old, f_new, device)
            stats["fallback"] = "ldc_empty_basis"
            return stats
        q_pre = q_pre[:, :k]
        q_post = q_post[:, :k]

        try:
            svals = torch.linalg.svdvals(q_pre.t() @ q_post)
            subspace_sim = float(svals.pow(2).mean().clamp(0.0, 1.0).item())
        except RuntimeError:
            subspace_sim = 0.0

        z_old = f_old.float() @ q_pre
        z_new = f_new.float() @ q_post
        transform, bias = self._identity_regularized_map(z_old, z_new, self.ldc_ridge)

        values = torch.stack([self.bank[c] for c in classes], dim=0).to(device=device, dtype=torch.float32)
        coord = values @ q_pre
        old_parallel = coord @ q_pre.t()
        old_perp = values - old_parallel
        transported_parallel = (coord @ transform + bias.view(1, -1)) @ q_post.t()
        transported = old_perp + transported_parallel

        value_energy = values.pow(2).sum(dim=1).clamp_min(1e-12)
        rel = coord.pow(2).sum(dim=1) / value_energy
        beta = (float(self.sg_beta) * subspace_sim * rel).clamp(0.0, 1.0).view(-1, 1)
        updated_values = values * (1.0 - beta) + transported * beta
        drift = updated_values - values
        for row, class_id in enumerate(classes):
            self.bank[int(class_id)] = updated_values[row].detach().cpu()
        return {
            "updated": len(classes),
            "mean_drift_norm": float(drift.norm(p=2, dim=1).mean().item()),
            "sg_basis_dim": int(k),
            "sg_subspace_sim": float(subspace_sim),
            "sg_beta_mean": float(beta.mean().item()),
            "sg_beta_max": float(beta.max().item()),
            "sg_rel_mean": float(rel.mean().item()),
            "ldc_ridge": float(self.ldc_ridge),
        }

    # ---------- post-merge drift transfer ----------
    @torch.no_grad()
    def apply_drift_after_merge(self, encode_fn, device, basis_fn=None):
        if (not self.enabled) or (self._anchor_x is None):
            self._anchor_x = None
            self._anchor_f_old = None
            self._basis_pre = None
            return None
        anchor_x = self._anchor_x.to(device)
        f_new = encode_fn(anchor_x)
        f_old = self._anchor_f_old.to(device)
        basis_post = basis_fn() if basis_fn is not None else None
        q_pre = self._basis_pre
        q_post = None if basis_post is None else basis_post.detach().float().cpu()
        if q_post is not None:
            self.stable_basis = q_post

        mode = self.transport_mode
        if mode in {"none", "off", "disabled"}:
            stats = {"updated": 0, "mean_drift_norm": 0.0}
        elif not self.bank:
            stats = {"updated": 0, "mean_drift_norm": 0.0}
        elif mode in {"ldc", "ldc_svd", "linear", "learned"}:
            stats = self._apply_ldc(f_old, f_new, device)
        elif mode in {"sg_ldc", "sg-ldc", "subspace", "subspace_gated", "svd_aware"}:
            stats = self._apply_sg_ldc(f_old, f_new, q_pre, q_post, device)
        else:
            stats = self._apply_translation_drift(f_old, f_new, device)

        stats.update({
            "mode": mode,
            "anchor_count": int(anchor_x.size(0)),
        })
        self._anchor_x = None
        self._anchor_f_old = None
        self._basis_pre = None
        return stats

    # ---------- current task prototype computation ----------
    @torch.no_grad()
    def refresh_task_prototypes(self, encode_fn, loader, task_id, class_range, device):
        if not self.enabled:
            return None
        start, end = int(class_range[0]), int(class_range[1])
        sums, counts = {}, {}
        for batch in loader:
            x, y = batch[1].to(device), batch[2].to(device)
            valid = (y >= start) & (y < end)
            if not bool(valid.any().item()):
                continue
            xv, yv = x[valid], y[valid]
            fv = encode_fn(xv)
            for c in yv.unique().tolist():
                m = (yv == c)
                v = fv[m].sum(dim=0).detach()
                key = int(c)
                if key in sums:
                    sums[key] = sums[key] + v
                    counts[key] = counts[key] + int(m.sum().item())
                else:
                    sums[key] = v
                    counts[key] = int(m.sum().item())
        for c, s in sums.items():
            self.bank[int(c)] = (s / max(1, counts[c])).detach().cpu()
            self.class_to_task[int(c)] = int(task_id)
        return {"added_classes": len(sums), "total_in_bank": len(self.bank)}


# ============================================================
# ProtoFA — supervised contrastive loss using the bank
# ============================================================

class ProtoFA:
    def __init__(self, bank, lambda_=0.0, temperature=0.05, warmup_ratio=0.0,
                 min_classes=2):
        self.bank = bank                       # MTDCBank
        self.lambda_ = float(lambda_)
        self.temperature = float(temperature)
        self.warmup_ratio = float(warmup_ratio)
        self.min_classes = int(min_classes)

    @property
    def enabled(self):
        return (self.bank is not None) and self.bank.enabled and self.lambda_ > 0.0

    def loss_weight(self, epoch, total_epochs):
        if not self.enabled:
            return 0.0
        warm = max(0.0, self.warmup_ratio)
        if warm <= 0.0:
            return self.lambda_
        w_epochs = max(1, int(round(total_epochs * warm)))
        scale = min(1.0, (epoch + 1) / w_epochs)
        return self.lambda_ * scale

    def contrast_loss(self, features, targets_global, device):
        if not self.enabled:
            return None
        if (not self.bank.bank) or (len(self.bank.bank) < self.min_classes):
            return None
        classes = sorted(self.bank.bank.keys())
        proto_parts = [torch.stack(
            [self.bank.bank[c] for c in classes], dim=0
        ).to(device=device, dtype=features.dtype).detach()]
        cls_parts = [torch.tensor(classes, device=device, dtype=torch.long)]

        # During task-t training, the persistent bank only contains old classes.
        # Add detached current-batch class centers so new-class samples have
        # positive anchors, while old bank prototypes still serve as negatives.
        bank_classes = set(int(c) for c in classes)
        batch_protos, batch_classes = [], []
        labels = targets_global.detach().long()
        for c in labels.unique().tolist():
            c = int(c)
            if c in bank_classes:
                continue
            mask = labels == c
            if not bool(mask.any().item()):
                continue
            batch_protos.append(features.detach()[mask].mean(dim=0))
            batch_classes.append(c)
        if batch_protos:
            proto_parts.append(torch.stack(batch_protos, dim=0).to(device=device, dtype=features.dtype))
            cls_parts.append(torch.tensor(batch_classes, device=device, dtype=torch.long))

        proto = torch.cat(proto_parts, dim=0)
        cls_t = torch.cat(cls_parts, dim=0)

        f = F.normalize(features.float(), dim=1)
        p = F.normalize(proto.float(), dim=1)
        logits = (f @ p.t()) / max(self.temperature, 1e-6)

        eq = (cls_t.unsqueeze(0) == targets_global.unsqueeze(1))
        valid = eq.any(dim=1)
        if int(valid.sum().item()) == 0:
            return None
        pos = eq.long().argmax(dim=1)
        return F.cross_entropy(logits[valid], pos[valid])


# ============================================================
# Router hit evaluation — diagnostic
# ============================================================

@torch.no_grad()
def router_hit_at_k(bank, encode_fn, loader, device,
                    class_to_task_fn=None, ks=(1, 2, 3),
                    basis=None, basis_alpha=0.0):
    """Evaluate prototype-based task routing accuracy.

    For each sample x with true class y:
      1. f = encode_fn(x)                        (shared CLS feature)
      2. score_c = cos(f, μ_c) for every c in bank
      3. score_t = max_{c in task t} score_c
      4. hit@k = (true_task(y) in top-k predicted tasks)

    Args:
        bank: MTDCBank
        encode_fn: callable(x) -> (B, d) shared features (no grad needed)
        loader: yields (_, x, y)
        device: torch device
        class_to_task_fn: optional callable(class_id) -> task_id;
            if None, uses bank.class_to_task
        ks: tuple of top-k values to report

    Returns:
        dict with hit_at_k for each k, total samples, and per-task breakdown.
    """
    if (bank is None) or (not bank.enabled) or (not bank.bank):
        return None
    if class_to_task_fn is None:
        if not bank.class_to_task:
            return None
        class_to_task_fn = lambda c: bank.class_to_task.get(int(c), -1)

    classes = sorted(bank.bank.keys())
    proto = torch.stack(
        [bank.bank[c] for c in classes], dim=0
    ).to(device=device, dtype=torch.float32).detach()
    proto_raw = F.normalize(proto, dim=1)
    basis_alpha = float(max(0.0, min(1.0, basis_alpha)))
    basis_dev = None
    proto_basis = None
    if basis is not None and basis_alpha > 0.0:
        basis_dev = basis.to(device=device, dtype=torch.float32)
        proto_basis = F.normalize(proto @ basis_dev, dim=1)
    cls_arr = torch.tensor(classes, device=device, dtype=torch.long)
    task_of_class = torch.tensor(
        [class_to_task_fn(c) for c in classes],
        device=device, dtype=torch.long,
    )
    task_ids = task_of_class.unique().sort().values   # ascending unique task ids
    num_tasks = int(task_ids.numel())

    # build (num_classes, num_tasks) one-hot for max-pooling class scores -> task scores
    task_to_idx = {int(t.item()): i for i, t in enumerate(task_ids)}
    task_membership = torch.full((len(classes),), -1, device=device, dtype=torch.long)
    for i, t in enumerate(task_of_class.tolist()):
        task_membership[i] = task_to_idx[int(t)]

    max_k = max(ks)
    totals = {k: 0 for k in ks}
    n = 0
    per_task_hit1 = {int(t.item()): [0, 0] for t in task_ids}  # [hit, total]

    for batch in loader:
        x = batch[1].to(device)
        y = batch[2].to(device)
        f = encode_fn(x)
        f_float = f.float()
        f = F.normalize(f_float, dim=1)
        # (B, C) class similarity
        sim_c = f @ proto_raw.t()
        if proto_basis is not None and basis_dev is not None:
            sim_basis = F.normalize(f_float @ basis_dev, dim=1) @ proto_basis.t()
            sim_c = sim_c * (1.0 - basis_alpha) + sim_basis * basis_alpha
        # aggregate class scores to task scores via max  (torch 1.11 compatible)
        # sim_t[b, j] = max_{i: task_membership[i]==j} sim_c[b, i]
        sim_t_list = []
        for j in range(num_tasks):
            mask = (task_membership == j)
            if not bool(mask.any().item()):
                sim_t_list.append(
                    torch.full((sim_c.size(0),), -1e9,
                               device=device, dtype=sim_c.dtype)
                )
            else:
                sim_t_list.append(sim_c[:, mask].max(dim=1).values)
        sim_t = torch.stack(sim_t_list, dim=1)
        topk = min(max_k, num_tasks)
        _, topk_idx = sim_t.topk(topk, dim=1)         # (B, topk)
        topk_tasks = task_ids[topk_idx]               # (B, topk)
        true_task = torch.tensor(
            [class_to_task_fn(int(c)) for c in y.tolist()],
            device=device, dtype=torch.long,
        )
        n += int(y.numel())
        for k in ks:
            kk = min(k, topk)
            hit = (topk_tasks[:, :kk] == true_task.unsqueeze(1)).any(dim=1)
            totals[k] += int(hit.sum().item())
            if k == 1:
                for b in range(y.size(0)):
                    t_true = int(true_task[b].item())
                    if t_true in per_task_hit1:
                        per_task_hit1[t_true][1] += 1
                        if bool(hit[b].item()):
                            per_task_hit1[t_true][0] += 1

    result = {f"hit@{k}": (totals[k] / max(1, n)) for k in ks}
    result["total"] = n
    result["per_task_hit@1"] = {
        t: (h / max(1, c)) for t, (h, c) in per_task_hit1.items()
    }
    return result
