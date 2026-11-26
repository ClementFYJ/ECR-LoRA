#!/usr/bin/env python
"""Run a repo's main.py unchanged and record PyTorch peak GPU memory every 10 s and at exit.
usage (from the repo dir): python ../queue/peak_wrap.py <out.json> main.py <args...>"""
import atexit, json, runpy, sys, threading, time
import torch
out = sys.argv[1]
sys.argv = sys.argv[2:]
sys.path.insert(0, '.')
start = time.time()
def dump(final=False):
    if torch.cuda.is_available():
        json.dump({'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20,
                   'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20,
                   'device': torch.cuda.get_device_name(0), 'elapsed_s': time.time() - start, 'final': final}, open(out, 'w'), indent=1)
def loop():
    while True:
        time.sleep(10); dump()
threading.Thread(target=loop, daemon=True).start()
atexit.register(lambda: dump(True))
runpy.run_path('main.py', run_name='__main__')
