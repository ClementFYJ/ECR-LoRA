#!/usr/bin/env python3
"""Portable entry point for frozen experiment recipes; no cluster-specific scheduler."""
import argparse,json,os,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PATH_KEYS={'log_root','logdir','result_output_dir','checkpoint_output_dir','audit_output_dir','online_core_prior_out_dir','online_unified_formula_out_dir','out_dir','output_dir','result_dir','save_dir','ckpt_dir','checkpoint_dir','log_dir'}

def load(p):return json.load(open(p,encoding='utf-8'))
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment',nargs='?');p.add_argument('--list',action='store_true');p.add_argument('--group');p.add_argument('--device',default='0');p.add_argument('--seed',type=int,nargs='+');p.add_argument('--data-root',type=Path,default=ROOT/'data');p.add_argument('--output-root',type=Path,default=ROOT/'results'/'rebuttal');p.add_argument('--save-checkpoints',action='store_true');p.add_argument('--measure-training',action='store_true');p.add_argument('--dry-run',action='store_true');p.add_argument('--benchmark',choices=['e5','paired','bs1','residual-merge']);p.add_argument('--checkpoint',type=Path);p.add_argument('--tasks',type=int);p.add_argument('--benchmark-out',type=Path);a=p.parse_args()
 rows=load(ROOT/'rebuttal/EXPERIMENTS.json');matching=[r for r in rows if not a.group or r['id'].startswith(a.group+'/')]
 if a.list or not a.experiment:
  for r in matching:print(r['id'],r['variant'],r['run_seeds'],sep='\t')
  return
 table={r['id']:r for r in rows}
 if a.experiment not in table:p.error('Unknown experiment ID; use --list.')
 r=table[a.experiment];code=ROOT/'rebuttal/variants'/r['variant'];cfg=load(ROOT/r['config']);out=a.output_root.expanduser().resolve()/r['id'];data_root=a.data_root.expanduser().resolve()
 for key,val in list(cfg.items()):
  if key in ('data_path','data_root') and isinstance(val,str) and val.startswith('data/'):
   cfg[key]=str(data_root/val[len('data/'):])
  elif key in PATH_KEYS or (isinstance(val,str) and val.startswith('results/rebuttal/')):
   cfg[key]=str(out/key)
  elif isinstance(val,str) and val.startswith('artifacts/'):
   cfg[key]=str(ROOT/val)
 if a.seed is not None:cfg['seed']=a.seed
 elif r.get('run_seeds') is not None:cfg['seed']=r['run_seeds']
 if r['entry']=='positional':cfg['device']=a.device.split(',')
 else:cfg['device']=a.device
 env=dict(os.environ);env.pop('ECR_SAR_MODE',None);env.pop('ECR_CER_SHUFFLE',None)
 if r['variant']=='mirror':env['ECR_SAR_MODE']='mirror'
 if r['variant']=='shuffled_cer':env['ECR_CER_SHUFFLE']='1'
 # Keep scientific settings as stored unless explicitly overridden by CLI.
 conf=out/'effective_config.json'
 if r['entry']=='positional':cmd=[sys.executable,'-B','main.py',str(conf)]
 else:cmd=[sys.executable,'-B','main.py','--config',str(conf),'--device',a.device,'--log_tag',r['id'].split('/')[-1]]+(['--save_ckp'] if a.save_checkpoints else [])
 if a.measure_training:
  if r['entry']=='positional':p.error('Training peak wrapper supports flag-based entry points only.')
  cmd=[sys.executable,'-B',str(ROOT/'rebuttal/benchmarks/peak_wrap.py'),str(out/'training_peak.json')]+cmd[2:]
 if a.benchmark:
  if not a.checkpoint or not a.tasks:p.error('--benchmark requires --checkpoint and --tasks')
  script={'e5':'e5_bench.py','paired':'e5_bench_paired.py','bs1':'e5_bench_bs1.py','residual-merge':'eval_residual_merge.py'}[a.benchmark]
  dst=(a.benchmark_out or out/(a.benchmark+'.json')).resolve();cmd=[sys.executable,'-B',str(ROOT/'rebuttal/benchmarks'/script),'--config',str(conf),'--ckpt',str(a.checkpoint.resolve()),'--tasks',str(a.tasks),'--out',str(dst)]
  if a.benchmark=='residual-merge':cmd+=['--seed',str(cfg['seed'][0] if isinstance(cfg['seed'],list) else cfg['seed'])]
  else:cmd+=['--method','cllora' if r['variant'].startswith('cllora') else 'ecr']
  # Original benchmarks use cuda:0. Map requested physical card to logical 0.
  if ',' in a.device or a.device=='-1':p.error('The original latency scripts need one CUDA GPU.')
  env['CUDA_VISIBLE_DEVICES']=a.device
 if a.dry_run:print(json.dumps({'cwd':str(code),'command':cmd,'config':cfg,'switches':{k:env[k] for k in ['ECR_SAR_MODE','ECR_CER_SHUFFLE'] if k in env}},indent=2));return
 if not code.is_dir():p.error('Variant files missing.')
 for key in ['data_path','data_root']:
  path=cfg.get(key)
  if path and 'cifar' not in str(cfg.get('dataset','')).lower() and 'toy' not in str(cfg.get('dataset','')).lower() and not Path(path).exists():p.error(f'Dataset missing: {path}. See scripts/prepare_rebuttal_data.py and REPRODUCING.md.')
 out.mkdir(parents=True,exist_ok=True)
 if a.benchmark:dst.parent.mkdir(parents=True,exist_ok=True)
 if conf.exists():
  if load(conf)!=cfg:p.error(f'Existing effective config differs: {conf}. Choose another --output-root.')
 else:conf.write_text(json.dumps(cfg,indent=2)+'\n')
 print('Running',r['id'],'using',r['variant'],flush=True)
 subprocess.run(cmd,cwd=code,env=env,check=True)
if __name__=='__main__':main()
