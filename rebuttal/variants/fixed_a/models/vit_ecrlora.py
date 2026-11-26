import math
from functools import partial

import torch
import torch.nn as nn

from models.vit_lora import (
    DropPath,
    LayerScale,
    LoRA,
    Mlp,
    PatchEmbed,
    VisionTransformer as BaseVisionTransformer,
    build_model_with_cfg,
    checkpoint_filter_fn,
    resolve_pretrained_cfg,
)


@torch.no_grad()
def _normalize(values, eps=1e-12):
    values = torch.clamp(values, min=0.0)
    if not values.numel():
        return values
    return torch.clamp(values / torch.clamp(values.max(), min=eps), 0.0, 1.0)


@torch.no_grad()
def _svd_to_lora(target, rank, fallback_rows=None):
    d_out, d_in = target.shape
    B = torch.zeros(d_out, rank, device=target.device, dtype=target.dtype)
    A = torch.zeros(rank, d_in, device=target.device, dtype=target.dtype)
    active = 0

    if target.norm().item() > 1e-12:
        U, S, Vt = torch.linalg.svd(target, full_matrices=False)
        active = min(rank, S.shape[0])
        for idx in range(active):
            sigma_sqrt = torch.sqrt(torch.clamp(S[idx], min=0.0))
            B[:, idx] = U[:, idx] * sigma_sqrt
            A[idx, :] = Vt[idx, :] * sigma_sqrt

    if fallback_rows is not None and active < rank:
        A[active:, :] = fallback_rows[active:, :].to(device=target.device, dtype=target.dtype)

    return B, A, active


class SharedBranchLoRA(nn.Module):
    def __init__(self, dim, r, seed_A_from_core=True):
        super().__init__()
        self.dim = dim
        self.rank = r
        self.seed_A_from_core = seed_A_from_core

        self.core = LoRA(dim, r, "shared")
        self.old = LoRA(dim, r, "zero")
        self.new = LoRA(dim, r, "specific")

        self.register_buffer("precision", torch.zeros(r))
        self.register_buffer("task_precision", torch.zeros(r))

        self._sar_core_basis = None

    def init_parameters(self):
        self.core.init_parameters()
        self.old.init_parameters()
        self.new.init_parameters()
        self.reinit_new_from_core()

    @torch.no_grad()
    def reinit_new_from_core(self):
        if self.seed_A_from_core:
            self.new.lora_A.weight.copy_(self.core.lora_A.weight)
            self.new.lora_B.weight.zero_()
        else:
            self.new.init_parameters()

    @torch.no_grad()
    def save_old(self):
        self.old.load_state_dict(self.core.state_dict())

    @torch.no_grad()
    def save_new_as_old(self):
        self.old.load_state_dict(self.new.state_dict())

    def forward(self, x, use_new):
        if use_new:
            return self.core(x) + self.new(x)
        return self.old(x)

    @torch.no_grad()
    def prepare_sar_basis(self):
        """Cache the left singular subspace of the consolidated core."""
        delta_core = self.core.lora_B.weight.data @ self.core.lora_A.weight.data
        if delta_core.norm().item() < 1e-8:
            self._sar_core_basis = None
            return
        U_c, _, _ = torch.linalg.svd(delta_core, full_matrices=False)
        r_c = min(self.rank, U_c.shape[1])
        self._sar_core_basis = U_c[:, :r_c].contiguous()

    def invalidate_sar_basis(self):
        self._sar_core_basis = None

    def sar_loss(self):
        """Penalize candidate energy outside the consolidated core subspace."""
        if self._sar_core_basis is None:
            with torch.no_grad():
                delta_core = self.core.lora_B.weight.data @ self.core.lora_A.weight.data
                if delta_core.norm().item() < 1e-8:
                    return torch.tensor(0.0, device=delta_core.device, dtype=delta_core.dtype)
                U_c, _, _ = torch.linalg.svd(delta_core, full_matrices=False)
                r_c = min(self.rank, U_c.shape[1])
                U_c = U_c[:, :r_c]
        else:
            U_c = self._sar_core_basis

        delta_new = self.new.lora_B.weight @ self.new.lora_A.weight
        proj = U_c @ (U_c.T @ delta_new)
        residual = delta_new - proj
        return (residual ** 2).sum()

    @torch.no_grad()
    def reset_task_precision(self):
        self.task_precision.zero_()

    @torch.no_grad()
    def accumulate_task_precision(self):
        grad = self.new.lora_B.weight.grad
        if grad is not None:
            self.task_precision += grad.detach().pow(2).mean(dim=0)

    @torch.no_grad()
    def fallback_task_precision(self):
        return _normalize(self.new.lora_B.weight.data.pow(2).mean(dim=0))

    @torch.no_grad()
    def finalize_task_precision(self, seen_batches):
        if seen_batches > 0:
            self.task_precision.copy_(_normalize(self.task_precision / float(seen_batches)))
        else:
            self.task_precision.copy_(self.fallback_task_precision())

    @torch.no_grad()
    def merge_into_core(
        self,
        damping=1e-3,
        rho=0.9,
        update_precision=True,
        reset_new=True,
    ):
        """Apply Fisher-guided consolidation and restore the fixed rank."""
        old_memory = self.core.lora_B.weight.data @ self.core.lora_A.weight.data
        delta_new = self.new.lora_B.weight.data @ self.new.lora_A.weight.data
        old_precision = self.precision.to(device=delta_new.device, dtype=delta_new.dtype)
        task_precision = self.task_precision.to(device=delta_new.device, dtype=delta_new.dtype)
        if task_precision.numel() != self.rank or float(task_precision.max().item()) <= 0.0:
            task_precision = self.fallback_task_precision().to(device=delta_new.device, dtype=delta_new.dtype)

        if old_memory.norm().item() < 1e-8:
            gamma = 1.0
            gamma_vec = torch.ones(self.rank, device=delta_new.device, dtype=delta_new.dtype)
            target = delta_new
        else:
            old_mean = float(torch.clamp(old_precision.mean(), min=0.0).item()) if old_precision.numel() else 0.0
            new_mean = float(torch.clamp(task_precision.mean(), min=0.0).item()) if task_precision.numel() else 0.0
            gamma = new_mean / max(old_mean + new_mean + damping, 1e-12)
            gamma_vec = torch.full((self.rank,), gamma, device=delta_new.device, dtype=delta_new.dtype)
            target = old_memory + gamma * delta_new

        singular_values = torch.linalg.svdvals(target.cpu()).tolist()
        fixed_initial = getattr(self, "shared_a_policy", "seed_from_core") == "fixed_initial"
        if fixed_initial:
            assert torch.equal(self.core.lora_A.weight, self.initial_A), "Core A changed"
            assert torch.equal(self.new.lora_A.weight, self.initial_A), "Candidate A changed"
            assert not self.new.lora_A.weight.requires_grad, "Candidate A must be frozen"
            # Exact factor-space absorption at fixed A, preserving the same target BA.
            if old_memory.norm().item() < 1e-8:
                B_next = self.new.lora_B.weight.detach().clone()
            else:
                B_next = self.core.lora_B.weight + gamma * self.new.lora_B.weight
            A_next = self.initial_A
        else:
            B_next, A_next, _ = _svd_to_lora(target, self.rank, fallback_rows=self.core.lora_A.weight.data)
        self.core.lora_B.weight.copy_(B_next)
        self.core.lora_A.weight.copy_(A_next)

        if update_precision:
            self.precision.copy_(rho * old_precision + (1.0 - rho) * task_precision)

        if reset_new:
            self.reinit_new_from_core()

        result = {
            "gamma": gamma,
            "singular_values": singular_values,
            "old_precision": float(torch.clamp(old_precision.mean(), min=0.0).item()) if old_precision.numel() else 0.0,
            "new_precision": float(torch.clamp(task_precision.mean(), min=0.0).item()) if task_precision.numel() else 0.0,
            "old_norm": float(old_memory.norm().item()),
            "new_norm": float(delta_new.norm().item()),
        }
        if fixed_initial:
            merged = self.core.lora_B.weight @ self.core.lora_A.weight
            result.update(shared_a_policy="fixed_initial",
                          a_max_abs_change=float((self.core.lora_A.weight-self.initial_A).abs().max()),
                          merge_relative_error=float((merged-target).norm()/target.norm().clamp_min(1e-12)))
        return result


class Attention_LoRA(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        r=64,
        n_tasks=10,
        is_shared=False,
        is_specific=False,
        msa=None,
        seed_A_from_core=True,
    ):
        super().__init__()

        self.msa = msa or [0, 0, 0]
        self.is_shared = is_shared
        self.is_specific = is_specific
        self.dim = dim
        self.rank = r
        self.gamma_index = {
            projection: index
            for index, projection in enumerate(
                projection for projection, enabled in enumerate(self.msa) if enabled
            )
        }
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        if is_shared:
            self.shared_q = SharedBranchLoRA(dim, r, seed_A_from_core=seed_A_from_core) if self.msa[0] else None
            self.shared_k = SharedBranchLoRA(dim, r, seed_A_from_core=seed_A_from_core) if self.msa[1] else None
            self.shared_v = SharedBranchLoRA(dim, r, seed_A_from_core=seed_A_from_core) if self.msa[2] else None
        else:
            self.shared_q = None
            self.shared_k = None
            self.shared_v = None

        if is_specific:
            self.lora_q = nn.ModuleList([LoRA(dim, r, "specific") for _ in range(n_tasks)]) if self.msa[0] else None
            self.lora_k = nn.ModuleList([LoRA(dim, r, "specific") for _ in range(n_tasks)]) if self.msa[1] else None
            self.lora_v = nn.ModuleList([LoRA(dim, r, "specific") for _ in range(n_tasks)]) if self.msa[2] else None
        else:
            self.lora_q = None
            self.lora_k = None
            self.lora_v = None

    def init_param(self):
        if self.is_shared:
            for branch in self.iter_shared_branches():
                branch.init_parameters()
        if self.is_specific:
            for modules in [self.lora_q, self.lora_k, self.lora_v]:
                if modules is None:
                    continue
                for module in modules:
                    module.init_parameters()

    def iter_shared_branches(self):
        for branch in [self.shared_q, self.shared_k, self.shared_v]:
            if branch is not None:
                yield branch

    def iter_named_shared_branches(self):
        for proj, branch in [("q", self.shared_q), ("k", self.shared_k), ("v", self.shared_v)]:
            if branch is not None:
                yield proj, branch

    @torch.no_grad()
    def save_old_shared_lora(self):
        for branch in self.iter_shared_branches():
            branch.save_old()

    @torch.no_grad()
    def reinit_new_shared_lora(self):
        for branch in self.iter_shared_branches():
            branch.reinit_new_from_core()

    def sar_loss(self):
        total = None
        count = 0
        for branch in self.iter_shared_branches():
            loss = branch.sar_loss()
            total = loss if total is None else total + loss
            count += 1
        if total is None:
            return torch.tensor(0.0)
        return total / max(1, count)

    def prepare_sar_basis(self):
        for branch in self.iter_shared_branches():
            branch.prepare_sar_basis()

    def invalidate_sar_basis(self):
        for branch in self.iter_shared_branches():
            branch.invalidate_sar_basis()

    @torch.no_grad()
    def reset_task_precision(self):
        for branch in self.iter_shared_branches():
            branch.reset_task_precision()

    @torch.no_grad()
    def accumulate_task_precision(self):
        for branch in self.iter_shared_branches():
            branch.accumulate_task_precision()

    @torch.no_grad()
    def finalize_task_precision(self, seen_batches):
        for branch in self.iter_shared_branches():
            branch.finalize_task_precision(seen_batches)

    @torch.no_grad()
    def merge_shared_new_into_core(
        self,
        damping=1e-3,
        rho=0.9,
        update_precision=True,
        reset_new=True,
    ):
        stats = {}
        for proj, branch in self.iter_named_shared_branches():
            stats[proj] = branch.merge_into_core(
                damping=damping,
                rho=rho,
                update_precision=update_precision,
                reset_new=reset_new,
            )
        return stats

    @torch.no_grad()
    def save_new_as_old_shared_lora(self):
        if not self.is_shared:
            return
        for branch in self.iter_shared_branches():
            branch.save_new_as_old()

    def _apply_specific_lora(self, base, x, modules, task_id, residual_gamma, weight_idx):
        if modules is None:
            return base
        gamma_idx = self.gamma_index[int(weight_idx)]

        if torch.is_tensor(task_id) and task_id.dim() > 0:
            task_ids = task_id.to(device=x.device, dtype=torch.long).view(-1)
            if residual_gamma is None:
                residual_gamma = torch.ones(
                    x.size(0), len(self.gamma_index), device=x.device, dtype=x.dtype
                )
            else:
                residual_gamma = residual_gamma.to(device=x.device, dtype=x.dtype)
                if residual_gamma.dim() == 1:
                    residual_gamma = residual_gamma.view(1, -1).expand(x.size(0), -1)

            delta = torch.zeros_like(base)
            for current_task in task_ids.unique(sorted=True).tolist():
                sample_mask = task_ids == int(current_task)
                if not sample_mask.any().item():
                    continue
                weight = residual_gamma[sample_mask, gamma_idx].view(-1, 1, 1)
                update = modules[int(current_task)](x[sample_mask]) * weight
                delta[sample_mask] = update
            return base + delta

        current_task = int(task_id)
        if residual_gamma is None:
            residual_gamma = torch.ones(
                len(self.gamma_index), device=x.device, dtype=x.dtype
            )
        else:
            residual_gamma = residual_gamma.to(device=x.device, dtype=x.dtype)
        update = modules[current_task](x) * residual_gamma[gamma_idx]
        return base + update

    def _attention_output(self, q, k, v, batch_size, seq_len, channels):
        q = q.reshape(batch_size, seq_len, self.num_heads, -1).transpose(1, 2)
        k = k.reshape(batch_size, seq_len, self.num_heads, -1).transpose(1, 2)
        v = v.reshape(batch_size, seq_len, self.num_heads, -1).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(batch_size, seq_len, channels)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out

    def _base_qkv(self, x, use_new=False):
        B, N, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        if self.is_shared:
            if self.shared_q is not None:
                q = q + self.shared_q(x, use_new=use_new)
            if self.shared_k is not None:
                k = k + self.shared_k(x, use_new=use_new)
            if self.shared_v is not None:
                v = v + self.shared_v(x, use_new=use_new)

        return q, k, v, B, N, C

    def forward(self, x, task_id, residual_gamma=None, use_new=False):
        q, k, v, B, N, C = self._base_qkv(x, use_new=use_new)

        if self.is_specific:
            q = self._apply_specific_lora(q, x, self.lora_q, task_id, residual_gamma, 0)
            k = self._apply_specific_lora(k, x, self.lora_k, task_id, residual_gamma, 1)
            v = self._apply_specific_lora(v, x, self.lora_v, task_id, residual_gamma, 2)

        return self._attention_output(q, k, v, B, N, C)


class Block(nn.Module):
    def __init__(
        self,
        blk_id,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        init_values=None,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        n_tasks=10,
        rank=64,
        shared_pos=None,
        specific_pos=None,
        msa=None,
        seed_A_from_core=True,
    ):
        super().__init__()
        self.is_shared = blk_id in shared_pos
        self.is_specific = blk_id in specific_pos

        self.norm1 = norm_layer(dim)
        self.attn = Attention_LoRA(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            r=rank,
            n_tasks=n_tasks,
            is_shared=self.is_shared,
            is_specific=self.is_specific,
            msa=msa,
            seed_A_from_core=seed_A_from_core,
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x,
        task_id=None,
        residual_gamma=None,
        use_new=False,
    ):
        x = x + self.drop_path1(
            self.ls1(
                self.attn(
                    self.norm1(x),
                    task_id,
                    residual_gamma,
                    use_new,
                )
            )
        )
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x

class VisionTransformer(BaseVisionTransformer):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        num_classes=1000,
        global_pool="token",
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        representation_size=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        weight_init="",
        init_values=None,
        embed_layer=PatchEmbed,
        norm_layer=None,
        act_layer=None,
        block_fn=Block,
        n_tasks=10,
        rank=64,
        msa=None,
        shared_pos=None,
        specific_pos=None,
        seed_A_from_core=True,
        residual_gamma_upper=1.5,
        residual_gamma_init=1.0,
        residual_gamma_raw_init=None,
    ):
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            num_classes=num_classes,
            global_pool=global_pool,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            representation_size=representation_size,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            weight_init=weight_init,
            init_values=init_values,
            embed_layer=embed_layer,
            norm_layer=norm_layer,
            act_layer=act_layer,
            block_fn=block_fn,
            n_tasks=n_tasks,
            rank=rank,
            msa=msa,
            shared_pos=shared_pos,
            specific_pos=specific_pos,
        )

        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.residual_gamma_upper = float(residual_gamma_upper)
        self.residual_gamma_init = float(residual_gamma_init)
        self.residual_gamma_raw_init = residual_gamma_raw_init
        active_projection_count = sum(bool(enabled) for enabled in self.msa)
        self.residual_gamma_raw = nn.ParameterList(
            [
                nn.Parameter(torch.empty(len(self.specific_pos), active_projection_count))
                for _ in range(n_tasks)
            ]
        )
        self._init_residual_gamma()
        self.blocks = nn.Sequential(
            *[
                Block(
                    blk_id=i,
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    init_values=init_values,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                    act_layer=act_layer,
                    n_tasks=n_tasks,
                    rank=rank,
                    shared_pos=self.shared_pos,
                    specific_pos=self.specific_pos,
                    msa=self.msa,
                    seed_A_from_core=seed_A_from_core,
                )
                for i in range(depth)
            ]
        )

    def _gamma_raw_init(self):
        if self.residual_gamma_raw_init is not None:
            return float(self.residual_gamma_raw_init)
        upper = float(self.residual_gamma_upper)
        if upper <= 0.0:
            return -20.0
        init = max(1e-4, min(float(self.residual_gamma_init), upper - 1e-4))
        init_frac = max(1e-4, min(1.0 - 1e-4, init / upper))
        return math.log(init_frac / (1.0 - init_frac))

    @torch.no_grad()
    def _init_residual_gamma(self):
        raw_init = self._gamma_raw_init()
        for gamma_raw in self.residual_gamma_raw:
            gamma_raw.fill_(raw_init)

    def residual_gamma_values(self, max_task=None):
        if max_task is None:
            count = len(self.residual_gamma_raw)
        else:
            count = int(max_task) + 1
        raw = torch.stack(
            [self.residual_gamma_raw[idx].detach() for idx in range(count)], dim=0
        )
        return torch.sigmoid(raw) * float(self.residual_gamma_upper)

    def _effective_residual_gamma(self, task_id):
        return torch.sigmoid(self.residual_gamma_raw[task_id]) * float(
            self.residual_gamma_upper
        )

    def forward_shared(self, x, use_new=False):
        for pos in self.shared_pos:
            x = self.blocks[pos](x, use_new=use_new)
        return x

    def prepare_tokens(self, x):
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        return x

    def routing_split_index(self):
        if not self.specific_pos:
            return len(self.blocks)
        split = min(self.specific_pos)
        if any(pos >= split for pos in self.shared_pos):
            return None
        return split

    def supports_prefix_suffix_routing(self):
        return self.routing_split_index() is not None

    def forward_prefix_tokens(self, x, use_new=False):
        split = self.routing_split_index()
        if split is None:
            raise RuntimeError("Prefix/suffix routing is unsupported for the current shared/specific layout.")

        x = self.prepare_tokens(x)
        for i in range(split):
            blk = self.blocks[i]
            if i not in self.adapt_pos:
                x = blk(x)
            elif i in self.shared_pos:
                x = blk(x, use_new=use_new)
            else:
                raise RuntimeError("Specific adapters appear inside the shared routing prefix.")
        return x

    def _forward_feature_range(
        self,
        x,
        start,
        end,
        gamma_task_id,
        adapter_id,
        use_new=False,
    ):
        gamma_by_layer = self._effective_residual_gamma(gamma_task_id)
        for i in range(int(start), int(end)):
            blk = self.blocks[i]
            if i not in self.adapt_pos:
                x = blk(x)
                continue
            has_specific = i in self.specific_pos
            residual_gamma = (
                gamma_by_layer[self.specific_pos.index(i)] if has_specific else None
            )
            x = blk(
                x,
                adapter_id if has_specific else None,
                residual_gamma,
                use_new,
            )
        return x

    def forward_feature_from_prefix_tokens(self, x, task_id, use_new=False):
        split = self.routing_split_index()
        if split is None:
            raise RuntimeError("Prefix/suffix routing is unsupported for the current shared/specific layout.")
        x = self._forward_feature_range(
            x, split, len(self.blocks), task_id, task_id, use_new=use_new
        )
        x = self.norm(x)
        return x

    def forward_feature_from_prefix_tokens_with_adapter(self, x, task_id, adapter_id, use_new=False):
        split = self.routing_split_index()
        if split is None:
            raise RuntimeError("Prefix/suffix routing is unsupported for the current shared/specific layout.")
        x = self._forward_feature_range(
            x, split, len(self.blocks), task_id, adapter_id, use_new=use_new
        )
        x = self.norm(x)
        return x

    def forward_feature(self, x, task_id, use_new=False):
        return self._forward_feature_range(
            x, 0, len(self.blocks), task_id, task_id, use_new=use_new
        )

    def forward_feature_with_adapter(self, x, task_id, adapter_id, use_new=False):
        return self._forward_feature_range(
            x, 0, len(self.blocks), task_id, adapter_id, use_new=use_new
        )

    def forward_features(self, x, task_id=None, shared=False, use_new=False):
        x = self.prepare_tokens(x)

        if shared:
            x = self.forward_shared(x, use_new=use_new)
        else:
            x = self.forward_feature(x, task_id, use_new=use_new)

        x = self.norm(x)
        return x

    def forward_features_with_adapter(self, x, task_id, adapter_id, use_new=False):
        x = self.prepare_tokens(x)
        x = self.forward_feature_with_adapter(x, task_id=task_id, adapter_id=adapter_id, use_new=use_new)
        x = self.norm(x)
        return x

    def forward(self, x, task_id=None, shared=False, use_new=False):
        x = self.forward_features(x, task_id=task_id, shared=shared, use_new=use_new)
        return x


def _create_vision_transformer(variant, pretrained=False, **kwargs):
    if kwargs.get("features_only", None):
        raise RuntimeError("features_only not implemented for Vision Transformer models.")

    pretrained_cfg = resolve_pretrained_cfg(variant)
    default_num_classes = pretrained_cfg["num_classes"]
    num_classes = kwargs.get("num_classes", default_num_classes)
    repr_size = kwargs.pop("representation_size", None)
    if repr_size is not None and num_classes != default_num_classes:
        repr_size = None

    model = build_model_with_cfg(
        VisionTransformer,
        variant,
        pretrained,
        pretrained_cfg=pretrained_cfg,
        pretrained_strict=False,
        representation_size=repr_size,
        pretrained_filter_fn=checkpoint_filter_fn,
        pretrained_custom_load="npz" in pretrained_cfg["url"],
        **kwargs,
    )
    return model
