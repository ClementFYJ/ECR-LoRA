#!/usr/bin/env python
"""E5: inference latency / peak memory for ECR-LoRA and CL-LoRA, raw vs shared-prefix cached.

Run from inside the method's repo:
  python ../queue/e5_bench.py --method ecr|cllora --config <json> --ckpt <task_k.pth> --tasks T --out <json>
Modes: All-scan (raw / cached prefix) and Core-prior (raw / cached prefix, the core suffix reuses the same prefix).
Cached outputs are checked against raw outputs on real test images before any timing.
"""
import argparse, json, math, sys, time

import numpy as np
import torch

sys.path.insert(0, '.')
from torch.utils.data import DataLoader
from tools.inference_utils import build_model

ap = argparse.ArgumentParser()
ap.add_argument('--method', required=True, choices=['ecr', 'cllora'])
ap.add_argument('--config', required=True)
ap.add_argument('--ckpt', required=True)
ap.add_argument('--tasks', type=int, required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--check_images', type=int, default=256)
ap.add_argument('--check_only', action='store_true')
a = ap.parse_args()

cfg = json.load(open(a.config))
cfg.update(seed=0, config=a.config, device=0, num_workers=4)
model, dm, inc, args = build_model(cfg, a.ckpt, 0, a.tasks)
net = model.network.cuda().eval()
enc = net.image_encoder
inc_cls, fdim, T = net.increment, net.feature_dim, a.tasks
missing = [k for k in inc.missing_keys if 'lora' in k or 'block_weight' in k or 'residual_gamma' in k]
assert not missing and not inc.unexpected_keys, (missing[:5], inc.unexpected_keys[:5])


def head(feats_by_task):
    return torch.cat([net.fc.forward_all(f, t, inc=inc_cls, feature_dim=fdim) for t, f in enumerate(feats_by_task)], dim=1)


def cp_predict(core_logits, scan_logits):
    # Entropy-guided core prior, beta = 4 (Eqs. 10-12): within-task softmax + beta * negative normalised entropy.
    B = scan_logits.size(0)
    local = torch.softmax(scan_logits.view(B, T, inc_cls), dim=2)
    p = torch.softmax(core_logits.view(B, T, inc_cls), dim=2)
    prior = (p * torch.log(p.clamp_min(1e-12))).sum(2) / math.log(inc_cls)
    return (local + 4.0 * prior.unsqueeze(2)).view(B, -1).argmax(1)


if a.method == 'ecr':
    def prefix(x):
        return enc.forward_prefix_tokens(x, use_new=True)

    def suffix(x, p, t):
        return net.encode_task_features(x, t, use_new=True, prefix_tokens=p)

    def scan_raw(x):
        return head([net.encode_task_features(x, t, use_new=True) for t in range(T)])

    def core_raw(x):
        return head([net.forward_core_features(x, use_new=True)] * T)

    def core_suffix(x, p):
        backups = net._drop_specific_backups()
        try:
            return suffix(x, p, max(0, int(net._cur_task)))
        finally:
            net._restore_backups(backups)
else:
    split = len(enc.shared_pos)

    def prefix(x):
        x = enc.patch_embed(x)
        x = torch.cat((enc.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = enc.pos_drop(x + enc.pos_embed[:, :x.size(1), :])
        for i in range(split):
            x = enc.blocks[i](x, 0, None, True)
        return x

    def suffix(x, p, t, zero=False):
        for i in range(split, len(enc.blocks)):
            w = enc.block_weights[t][enc.specific_pos.index(i)]
            p = enc.blocks[i](p, t, torch.zeros_like(w) if zero else w, True)
        return enc.norm(p)[:, 0, :]

    def scan_raw(x):
        return net.interface(x)

    def core_raw(x):
        return head([net.forward_core_features(x, use_new=True)] * T)

    def core_suffix(x, p):
        return suffix(x, p, max(0, int(net._cur_task)), zero=True)


def scan_cached(x, p=None):
    p = prefix(x) if p is None else p
    return head([suffix(x, p, t) for t in range(T)])


modes = {
    'allscan_raw': lambda x: scan_raw(x).argmax(1),
    'allscan_cached': lambda x: scan_cached(x).argmax(1),
    'cp_raw': lambda x: cp_predict(core_raw(x), scan_raw(x)),
    'cp_cached': lambda x: (lambda p: cp_predict(head([core_suffix(x, p)] * T), scan_cached(x, p)))(prefix(x)),
}

# Equivalence on real test images.
ds = dm.get_dataset(np.arange(0, T * inc_cls), source='test', mode='test')
loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
check = {'images': 0, 'allscan_logit_maxdiff': 0.0, 'core_logit_maxdiff': 0.0, 'allscan_pred_agree': 0, 'cp_pred_agree': 0}
with torch.no_grad():
    for _, x, _ in loader:
        x = x.cuda()
        sr, sc = scan_raw(x), scan_cached(x)
        cr, cc = core_raw(x), head([core_suffix(x, prefix(x))] * T)
        check['allscan_logit_maxdiff'] = max(check['allscan_logit_maxdiff'], float((sr - sc).abs().max()))
        check['core_logit_maxdiff'] = max(check['core_logit_maxdiff'], float((cr - cc).abs().max()))
        check['allscan_pred_agree'] += int((sr.argmax(1) == sc.argmax(1)).sum())
        check['cp_pred_agree'] += int((cp_predict(cr, sr) == cp_predict(cc, sc)).sum())
        check['images'] += x.size(0)
        if check['images'] >= a.check_images:
            break
    sample = x

result = {'method': a.method, 'config': a.config, 'ckpt': a.ckpt, 'tasks': T, 'gpu': torch.cuda.get_device_name(0),
          'torch': torch.__version__, 'dtype': 'fp32', 'check': check, 'timing': {}}
print(json.dumps(check), flush=True)
if a.check_only:
    sys.exit(0)

# Paired timing for the CP overhead: All-scan and CP (both shared-prefix) alternate on every iteration, so both see the
# same GPU contention; report the median of per-pair ratios (robust on a shared GPU).
with torch.no_grad():
    x = sample[:1].contiguous()
    fa, fc = modes['allscan_cached'], modes['cp_cached']
    for _ in range(20):
        fa(x); fc(x)
    ta, tc = [], []
    for i in range(400):
        order = (fa, fc) if i % 2 == 0 else (fc, fa)
        for fn in order:
            torch.cuda.synchronize(); t0 = time.perf_counter(); fn(x); torch.cuda.synchronize()
            (ta if fn is fa else tc).append(time.perf_counter() - t0)
    ta, tc = np.array(ta) * 1000.0, np.array(tc) * 1000.0
    r = tc / ta
    result['timing']['paired'] = {'pairs': 400, 'allscan_cached_ms_median': float(np.median(ta)), 'cp_cached_ms_median': float(np.median(tc)),
                                  'cp_over_allscan_ratio_median': float(np.median(r)), 'ratio_q25': float(np.quantile(r, 0.25)), 'ratio_q75': float(np.quantile(r, 0.75))}
    print('PAIRED', json.dumps(result['timing']['paired']), flush=True)
json.dump(result, open(a.out, 'w'), indent=1)
print('E5 DONE', a.out, flush=True)
