#!/usr/bin/env python3
"""Archived A-space diagnostic; point at a generated checkpoint directory."""
import argparse,re,torch
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoints',type=Path,required=True);p.add_argument('--tasks',type=int,nargs='+',default=[0,1,4,9]);a=p.parse_args();torch.set_num_threads(2)
files={int(re.fullmatch(r'task_(\d+)\.pth',f.name).group(1)):f for f in a.checkpoints.glob('task_*.pth') if re.fullmatch(r'task_(\d+)\.pth',f.name)}
missing=[i for i in a.tasks if i not in files]
if 0 not in files or missing:raise FileNotFoundError(f'Missing reference or task checkpoints: {missing}')
S={t:torch.load(files[t],map_location='cpu') for t in sorted(set([0]+a.tasks))}
for key in ['image_encoder.blocks.0.attn.shared_q.core.lora_A.weight','image_encoder.blocks.5.attn.shared_v.core.lora_A.weight']:
 A0=S[0][key].double();Q0=torch.linalg.svd(A0,full_matrices=False)[2];print(key,tuple(A0.shape))
 for t in a.tasks:
  A=S[t][key].double();_,sv,V=torch.linalg.svd(A,full_matrices=False);cos=torch.linalg.svdvals(V@Q0.T).clamp(max=1);ang=torch.rad2deg(torch.acos(cos)).max();rel=(A-A0).norm()/A0.norm();print(f'task{t}: rel_change_from_task0={rel:.4f} max_principal_angle_deg={ang:.6f} sv_top={sv[0]:.4f} sv_last={sv[-1]:.4f}')
