"""Read-only model observations and independent-RNG perturbations for E2/E3."""
import json
import time
from pathlib import Path
import torch


def event(args, kind, **data):
    root = args.get('audit_output_dir')
    if root:
        path = Path(root)
        path.mkdir(parents=True, exist_ok=True)
        with (path / 'events.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=time.time(), kind=kind, **data)) + '\n')


def perturb(learner, historical):
    mode = getattr(learner, 'rmc_direction', 'historical')
    if mode == 'historical':
        return historical
    if mode not in ('norm_matched_random', 'random'):
        raise ValueError(mode)
    if not hasattr(learner, '_noise_generator'):
        learner._noise_generator = torch.Generator(device=historical.device)
        learner._noise_generator.manual_seed(910000 + int(learner.args['seed']))
    with torch.no_grad():
        z = torch.randn(historical.shape, device=historical.device,
                        dtype=historical.dtype, generator=learner._noise_generator)
        old_norm = historical.norm(dim=1, keepdim=True)
        z_norm = z.norm(dim=1, keepdim=True)
        direction = old_norm * z / z_norm.clamp_min(1e-12) if mode == 'norm_matched_random' else z
        new_norm = direction.norm(dim=1, keepdim=True)
        cos = (historical * direction).sum(1, keepdim=True) / (old_norm * new_norm).clamp_min(1e-12)
        # CPU observations do not consume any RNG. Accumulate per epoch, all batches.
        stats = getattr(learner, '_noise_stats', [])
        stats.append(dict(max_norm_error=float((new_norm-old_norm).abs().max()),
                          mean_cos=float(cos.mean()), mean_abs_cos=float(cos.abs().mean()),
                          norm_ratio=float((new_norm/old_norm.clamp_min(1e-12)).mean())))
        learner._noise_stats = stats
    return direction.detach()


def core_snapshot(learner, phase):
    root = learner.args.get('audit_output_dir')
    if not root:
        return
    state = {k: v.detach().cpu().clone() for k, v in learner._active_network().state_dict().items()
             if '.shared_' in k}
    path = Path(root) / ('task_%02d_core_%s.pth' % (learner.cur_task, phase))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        torch.save(state, f)


def epoch_end(learner, epoch, started):
    if learner.device.type == 'cuda':
        torch.cuda.synchronize(learner.device)
    stats = getattr(learner, '_noise_stats', [])
    noise = {}
    if stats:
        noise = {k: (max(s[k] for s in stats) if k == 'max_norm_error'
                     else sum(s[k] for s in stats)/len(stats)) for k in stats[0]}
    learner._noise_stats = []
    event(learner.args, 'epoch', task=learner.cur_task, epoch=epoch+1,
          seconds=time.perf_counter()-started, noise=noise,
          peak_allocated_bytes=torch.cuda.max_memory_allocated(learner.device) if learner.device.type=='cuda' else 0,
          peak_reserved_bytes=torch.cuda.max_memory_reserved(learner.device) if learner.device.type=='cuda' else 0)
