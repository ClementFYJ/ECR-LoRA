#!/usr/bin/env python3
"""Materialize exact ImageNet splits with symlinks (no download or copying)."""
import argparse,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,default=ROOT/'data');p.add_argument('--dataset',choices=['imagenet-a','imagenet-r','all'],default='all');p.add_argument('--split',choices=['paper','pilot','all'],default='all');a=p.parse_args();root=a.data_root.resolve();datasets=['imagenet-a','imagenet-r'] if a.dataset=='all' else [a.dataset];splits=['paper','pilot'] if a.split=='all' else [a.split]
 for d in datasets:
  raw=root/d
  if not raw.is_dir():raise FileNotFoundError(f'Extract dataset first: {raw}')
  for split in splits:
   mroot=ROOT/'dataloaders/splits' if split=='paper' else ROOT/'rebuttal/splits/pilot';target=root/'paper-split'/d if split=='paper' else root/(d+'-pilot');planned=[]
   for part in ['train','test']:
    manifest=mroot/(d.replace('-','_')+'_'+part+'.txt')
    for line in manifest.read_text().splitlines():
     line=line.strip()
     if not line or line.startswith('#'):continue
     rel=Path(line)
     if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe manifest entry: '+line)
     src=next((q for q in [raw/rel,raw/part/rel,raw/('test' if part=='train' else 'train')/rel] if q.is_file()),None)
     if src is None:raise FileNotFoundError(f'Missing image for {split}/{d}: {line}')
     dest=target/part/rel
     if dest.exists() or dest.is_symlink():
      if dest.resolve()!=src.resolve():raise FileExistsError(f'Existing entry differs: {dest}')
     planned.append((src,dest))
   for src,dest in planned:
    if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);dest.symlink_to(os.path.relpath(src,dest.parent))
   print(split,d,len(planned),'manifest entries verified',target)
if __name__=='__main__':main()
