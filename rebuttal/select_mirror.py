#!/usr/bin/env python3
"""Select mirror lambda by the rebuttal's seed-0 All-scan Final rule; no reruns."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scores',nargs=3,type=Path,required=True,metavar='ONLINE_JSON',help='Full seed-0 online files in lambda order 0.2, 0.5, 1.0.');a=p.parse_args();scores={}
for l,f in zip(('0.2','0.5','1.0'),a.scores):
 d=json.load(open(f));s=d.get('summary',d);scores[l]=float(s['baselines']['allscan']['FAA'])
print(json.dumps({'rule':'best seed-0 All-scan FAA (use first lambda in fixed order for ties)','scores':scores,'selected_lambda':max(scores,key=scores.get)},indent=2))
