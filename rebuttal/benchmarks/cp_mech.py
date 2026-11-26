import json, math, sys, numpy as np, torch
sys.path.insert(0, '.')
from tools.inference_utils import build_model, collect_core_and_allscan, stack_task_logits, task_ids_from_targets, task_ranges, transform_candidate_logits, task_scores_from_core, flatten_task_logits
cfg, ck, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
a = json.load(open(cfg)); a.update(seed=seed, config=cfg, device=0); a.setdefault('max_tasks', a['sessions'])
model, dm, inc, args = build_model(a, ck, 0, 10)
print('missing', len(inc.missing_keys), 'unexpected', len(inc.unexpected_keys), flush=True)
args['num_workers'] = 8
with torch.no_grad():
    core, scan, y = collect_core_and_allscan(model, dm, args, 10)
r = task_ranges(args, 10); t = task_ids_from_targets(y, r); n = y.numel(); idx = torch.arange(n)
s = stack_task_logits(scan, r); local = transform_candidate_logits(s, 'prob'); prior = task_scores_from_core(core, r, 'neg_entropy')
work = local + 4.0 * prior.unsqueeze(2)
pct = lambda m: round(float(m.float().mean()) * 100, 2)
tid_all = s.max(2).values.argmax(1); tid_cp = work.max(2).values.argmax(1); tid_prior = prior.argmax(1); tid_core_max = task_scores_from_core(core, r, 'max').argmax(1); tid_local = local.max(2).values.argmax(1)
acc = lambda L: pct(flatten_task_logits(L, r).argmax(1) == y)
within_ok = s[idx, t].argmax(1) == (y - torch.tensor([r[i][0] for i in t.tolist()]))
print(json.dumps(dict(allscan=acc(s), cp=acc(work), task_id_allscan=pct(tid_all == t), task_id_cp=pct(tid_cp == t), task_id_core_entropy_only=pct(tid_prior == t), task_id_core_max_only=pct(tid_core_max == t), task_id_local_prob_only=pct(tid_local == t), within_task_acc=pct(within_ok),
    prior_gap_true_minus_best_other=round(float((prior[idx, t] - prior.masked_fill(torch.nn.functional.one_hot(t, 10).bool(), -9).max(1).values).mean()), 4),
    prior_range=round(float((prior.max(1).values - prior.min(1).values).mean()), 4), frac_prior_gap_over_0p25=pct((prior.topk(2, 1).values[:, 0] - prior.topk(2, 1).values[:, 1]) > 0.25))), flush=True)
