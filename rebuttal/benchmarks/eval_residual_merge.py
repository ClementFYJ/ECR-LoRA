#!/usr/bin/env python
"""FhwE W: merge all task residual LoRAs into one and run a single forward pass (inference only).

Run from the ecr repo:  python ../queue/merge_residual/eval_merge.py --config <json> --seed S --ckpt <task_9.pth> --tasks T --out <json>
For each specific block and Q/V projection, the merged update is  M = c * sum_t gamma_t * B_t A_t  with
c = 1/T (mean) or c = 1 (sum, task arithmetic). One feature is computed and scored by all task classifiers.
Reference rows (All-scan, CP, Core-only) are recomputed in the same script.
"""
import argparse, json, math, sys

import numpy as np
import torch

sys.path.insert(0, '.')
from torch.utils.data import DataLoader
from tools.inference_utils import build_model
from models.vit_ecrlora import Attention_LoRA

ap = argparse.ArgumentParser()
ap.add_argument('--config', required=True)
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--ckpt', required=True)
ap.add_argument('--tasks', type=int, required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()

cfg = json.load(open(a.config))
cfg.update(seed=a.seed, config=a.config, device=0, num_workers=4)
model, dm, inc, args = build_model(cfg, a.ckpt, 0, a.tasks)
net = model.network.cuda().eval()
enc = net.image_encoder
inc_cls, fdim, T = net.increment, net.feature_dim, a.tasks
missing = [k for k in inc.missing_keys if 'lora' in k or 'block_weight' in k or 'residual_gamma' in k]
assert not missing and not inc.unexpected_keys, (missing[:5], inc.unexpected_keys[:5])

_orig = Attention_LoRA._apply_specific_lora


def _patched(self, base, x, modules, task_id, residual_gamma, weight_idx):
    merged = getattr(self, '_merged', None)
    if merged is not None and modules is not None:
        return base + x @ merged[int(weight_idx)].t()
    return _orig(self, base, x, modules, task_id, residual_gamma, weight_idx)


Attention_LoRA._apply_specific_lora = _patched


@torch.no_grad()
def set_merge(scale):
    for i in enc.specific_pos:
        attn = enc.blocks[i].attn
        if scale is None:
            attn._merged = None
            continue
        layer = enc.specific_pos.index(i)
        merged = {}
        for widx, modules in enumerate([attn.lora_q, attn.lora_k, attn.lora_v]):
            if modules is None:
                continue
            g = attn.gamma_index[widx]
            merged[widx] = scale * sum(float(enc._effective_residual_gamma(t)[layer, g]) *
                                       (modules[t].lora_B.weight @ modules[t].lora_A.weight) for t in range(T))
        attn._merged = merged


def head(feats_by_task):
    return torch.cat([net.fc.forward_all(f, t, inc=inc_cls, feature_dim=fdim) for t, f in enumerate(feats_by_task)], dim=1)


def cp_predict(core_logits, scan_logits):
    B = scan_logits.size(0)
    local = torch.softmax(scan_logits.view(B, T, inc_cls), dim=2)
    p = torch.softmax(core_logits.view(B, T, inc_cls), dim=2)
    prior = (p * torch.log(p.clamp_min(1e-12))).sum(2) / math.log(inc_cls)
    return (local + 4.0 * prior.unsqueeze(2)).view(B, -1).argmax(1)


ds = dm.get_dataset(np.arange(0, T * inc_cls), source='test', mode='test')
loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
correct = {k: 0 for k in ['allscan', 'cp', 'core_only', 'merged_mean', 'merged_sum']}
n = 0
with torch.no_grad():
    for _, x, y in loader:
        x, y = x.cuda(), y.cuda()
        p = enc.forward_prefix_tokens(x, use_new=True)
        set_merge(None)
        scan = head([net.encode_task_features(x, t, use_new=True, prefix_tokens=p) for t in range(T)])
        backups = net._drop_specific_backups()
        try:
            core = head([net.encode_task_features(x, max(0, int(net._cur_task)), use_new=True, prefix_tokens=p)] * T)
        finally:
            net._restore_backups(backups)
        preds = {'allscan': scan.argmax(1), 'cp': cp_predict(core, scan), 'core_only': core.argmax(1)}
        for name, scale in (('merged_mean', 1.0 / T), ('merged_sum', 1.0)):
            set_merge(scale)
            preds[name] = head([net.encode_task_features(x, 0, use_new=True, prefix_tokens=p)] * T).argmax(1)
        set_merge(None)
        for k, v in preds.items():
            correct[k] += int((v == y).sum())
        n += y.numel()
res = {k: 100.0 * v / n for k, v in correct.items()}
res.update(n=n, tasks=T, seed=a.seed, ckpt=a.ckpt, config=a.config)
json.dump(res, open(a.out, 'w'), indent=1)
print('MERGE DONE', json.dumps(res), flush=True)
