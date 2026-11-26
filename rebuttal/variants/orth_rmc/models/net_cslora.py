import copy

import numpy as np
import torch
import torch.nn as nn

from models.modules.linears import CosineLinear
from models.vit_cslora import Attention_LoRA, _create_vision_transformer


class Net(nn.Module):
    """Shared-core and residual-adapter network."""

    def __init__(self, args):
        super().__init__()
        self.init_cls = int(args["init_cls"])
        self.increment = int(args["increment"])
        self.fc = None
        self.proxy_fc = None
        self._cur_task = -1
        self._device = args["device"][0]

        self.feature_dim = 768
        self.seed_A_from_core = bool(args.get("seed_A_from_core", True))
        self.reinit_shared_new_each_task = bool(args.get("reinit_shared_new_each_task", True))

        self.bounded_residual_enabled = bool(args.get("bounded_residual_enabled", False))
        self.bounded_residual_beta_init = float(args.get("bounded_residual_beta_init", 0.2))
        self.bounded_residual_beta_raw_init = args.get("bounded_residual_beta_raw_init", None)
        self.bounded_residual_clamp_upper = float(args.get("bounded_residual_clamp_upper", 0.5))
        self.bounded_residual_block_weight_softmax = bool(
            args.get("bounded_residual_block_weight_softmax", True)
        )
        self.bounded_residual_unified_gamma = bool(args.get("bounded_residual_unified_gamma", False))
        self.bounded_residual_gamma_upper = float(args.get("bounded_residual_gamma_upper", 1.5))
        self.bounded_residual_gamma_init = float(args.get("bounded_residual_gamma_init", 1.0))
        self.bounded_residual_gamma_raw_init = args.get("bounded_residual_gamma_raw_init", None)
        self.bounded_residual_norm_target = float(args.get("bounded_residual_norm_target", 0.0))
        self.bounded_residual_norm_eps = float(args.get("bounded_residual_norm_eps", 1e-6))

        model_kwargs = dict(
            patch_size=16,
            embed_dim=self.feature_dim,
            depth=12,
            num_heads=12,
            n_tasks=int(args["sessions"]),
            rank=int(args["rank"]),
            msa=args["msa"],
            shared_pos=args["shared_pos"],
            specific_pos=args["specific_pos"],
            seed_A_from_core=self.seed_A_from_core,
            bounded_residual_enabled=self.bounded_residual_enabled,
            bounded_residual_beta_init=self.bounded_residual_beta_init,
            bounded_residual_beta_raw_init=self.bounded_residual_beta_raw_init,
            bounded_residual_clamp_upper=self.bounded_residual_clamp_upper,
            bounded_residual_block_weight_softmax=self.bounded_residual_block_weight_softmax,
            bounded_residual_unified_gamma=self.bounded_residual_unified_gamma,
            bounded_residual_gamma_upper=self.bounded_residual_gamma_upper,
            bounded_residual_gamma_init=self.bounded_residual_gamma_init,
            bounded_residual_gamma_raw_init=self.bounded_residual_gamma_raw_init,
            bounded_residual_norm_target=self.bounded_residual_norm_target,
            bounded_residual_norm_eps=self.bounded_residual_norm_eps,
        )
        self.image_encoder = _create_vision_transformer(
            args["load"],
            pretrained=bool(args.get("pretrained", True)),
            **model_kwargs,
        )
        if isinstance(getattr(self.image_encoder, "head", None), nn.Linear):
            self.image_encoder.head = nn.Identity()

        for module in self.image_encoder.modules():
            if isinstance(module, Attention_LoRA):
                module.init_param()

        self.shared_attn_modules = [
            module
            for module in self.image_encoder.modules()
            if isinstance(module, Attention_LoRA) and module.is_shared
        ]

    def generate_fc(self, in_dim, out_dim):
        return CosineLinear(in_dim, out_dim)

    def update_fc(self, nb_classes):
        self._cur_task += 1
        cur_classes = self.init_cls if self._cur_task == 0 else self.increment
        self.proxy_fc = self.generate_fc(self.feature_dim, cur_classes).to(self._device)

        new_fc = self.generate_fc(self.feature_dim * (self._cur_task + 1), nb_classes).to(self._device)
        new_fc.reset_parameters_to_zero()
        if self.fc is not None:
            old_classes = self.fc.out_features
            new_fc.sigma.data.copy_(self.fc.sigma.data)
            new_fc.weight.data[:old_classes, :-self.feature_dim].copy_(self.fc.weight.data)
        self.fc = new_fc

        if self.reinit_shared_new_each_task:
            self.reinit_shared_new_lora()

    @torch.no_grad()
    def replace_fc(self, train_loader):
        self.image_encoder.eval()
        for task_id in range(self._cur_task + 1):
            feature_list, target_list = [], []
            for _, inputs, targets in train_loader:
                inputs = inputs.to(self._device, non_blocking=True)
                features = self.encode_task_features(inputs, task_id, use_new=True)
                feature_list.append(features.cpu())
                target_list.append(targets.cpu())

            features = torch.cat(feature_list, dim=0)
            targets = torch.cat(target_list, dim=0)
            for cls in np.unique(targets):
                cls = int(cls)
                idx = (targets == cls).nonzero().squeeze(-1)
                proto = features[idx].mean(dim=0).to(self._device)
                start = task_id * self.feature_dim
                end = start + self.feature_dim
                self.fc.weight.data[cls, start:end] = proto

    def active_adapter_id(self, task_id):
        return int(task_id)

    def feature_path_task_id(self, task_id):
        return int(task_id)

    def _task_class_range(self, task_id):
        task_id = int(task_id)
        if self.init_cls == self.increment:
            start = task_id * self.increment
            return start, start + self.increment
        if task_id == 0:
            return 0, self.init_cls
        start = self.init_cls + (task_id - 1) * self.increment
        return start, start + self.increment

    def encode_task_features_with_path(
        self,
        image,
        path_task_id,
        adapter_id,
        use_new=True,
        prefix_tokens=None,
    ):
        if prefix_tokens is not None:
            features = self.image_encoder.forward_feature_from_prefix_tokens_with_adapter(
                prefix_tokens,
                int(path_task_id),
                int(adapter_id),
                use_new=use_new,
            )
        else:
            features = self.image_encoder.forward_features_with_adapter(
                image,
                int(path_task_id),
                int(adapter_id),
                use_new=use_new,
            )
        return features[:, 0, :]

    def encode_task_features(self, image, task_id, use_new=True, prefix_tokens=None):
        return self.encode_task_features_with_path(
            image,
            path_task_id=int(task_id),
            adapter_id=self.active_adapter_id(task_id),
            use_new=use_new,
            prefix_tokens=prefix_tokens,
        )

    def forward_shared_features(self, image, use_new=True):
        return self.image_encoder(image, shared=True, use_new=use_new)[:, 0, :]

    def _drop_specific_backups(self):
        backups = []
        if not hasattr(self.image_encoder, "block_weights"):
            return backups
        raw_value = -20.0 if self.image_encoder.uses_bounded_residual() else 0.0
        upto = min(self._cur_task + 1, len(self.image_encoder.block_weights))
        for task_id in range(upto):
            weight = self.image_encoder.block_weights[task_id]
            backups.append((weight, weight.detach().clone()))
            weight.data.fill_(raw_value)
        return backups

    @staticmethod
    def _restore_backups(backups):
        for param, value in backups:
            param.data.copy_(value)

    def forward_core_features(self, image, use_new=True):
        backups = self._drop_specific_backups()
        try:
            task_id = max(0, int(self._cur_task))
            return self.encode_task_features(image, task_id, use_new=use_new)
        finally:
            self._restore_backups(backups)

    def forward(self, image, task_id):
        features = self.encode_task_features(image, task_id, use_new=True)
        return {"logits": self.proxy_fc(features), "features": features}

    @torch.no_grad()
    def interface(self, image, use_new=True, return_info=False):
        logits = []
        for task_id in range(self._cur_task + 1):
            features = self.encode_task_features(image, task_id, use_new=use_new)
            task_logits = self.fc.forward_all(
                features,
                task_id,
                inc=self.increment,
                feature_dim=self.feature_dim,
            )
            logits.append(task_logits)
        logits = torch.cat(logits, dim=1)
        if return_info:
            return logits, {"mode": "allscan", "num_seen_tasks": int(self._cur_task + 1)}
        return logits

    @torch.no_grad()
    def save_old_shared_lora(self):
        for module in self.shared_attn_modules:
            module.save_old_shared_lora()

    @torch.no_grad()
    def save_new_as_old_shared_lora(self):
        for module in self.shared_attn_modules:
            module.save_new_as_old_shared_lora()

    @torch.no_grad()
    def reinit_shared_new_lora(self):
        for module in self.shared_attn_modules:
            module.reinit_new_shared_lora()

    def compute_wsar_loss(self):
        losses = [module.wsar_loss().to(self._device) for module in self.shared_attn_modules]
        if not losses:
            return torch.tensor(0.0, device=self._device)
        return torch.stack(losses).mean()

    def prepare_wsar_basis(self):
        for module in self.shared_attn_modules:
            module.prepare_wsar_basis()

    def invalidate_wsar_basis(self):
        for module in self.shared_attn_modules:
            module.invalidate_wsar_basis()

    @torch.no_grad()
    def reset_task_precision(self):
        for module in self.shared_attn_modules:
            module.reset_task_precision()

    @torch.no_grad()
    def accumulate_task_precision(self):
        for module in self.shared_attn_modules:
            module.accumulate_task_precision()

    @torch.no_grad()
    def finalize_task_precision(self, seen_batches):
        for module in self.shared_attn_modules:
            module.finalize_task_precision(seen_batches)

    @torch.no_grad()
    def merge_shared_new_into_core(
        self,
        variant="closed",
        damping=1e-3,
        rho=0.9,
        merge_weight=None,
        task_index=None,
        update_precision=True,
        reset_new=True,
    ):
        return [
            module.merge_shared_new_into_core(
                variant=variant,
                damping=damping,
                rho=rho,
                merge_weight=merge_weight,
                task_index=task_index,
                update_precision=update_precision,
                reset_new=reset_new,
            )
            for module in self.shared_attn_modules
        ]

    @torch.no_grad()
    def backup_shared_state(self):
        return [copy.deepcopy(module.state_dict()) for module in self.shared_attn_modules]

    @torch.no_grad()
    def restore_shared_state(self, states):
        for module, state in zip(self.shared_attn_modules, states):
            module.load_state_dict(state)
