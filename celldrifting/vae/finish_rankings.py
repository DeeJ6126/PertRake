"""Resume ranking from the condition-indexed cache, retaining completed results."""
import ctypes
from pathlib import Path
from . import features as f
from .group_cache import fetch, build
import pandas as pd
import numpy as np
from functools import lru_cache
if __name__=='__main__':
 build()
 f.fetch=fetch
 f.common()
 if not (f.OUT/'hvg.csv').exists():f.rank_hvg()
 f.libtest=ctypes.CDLL(str(Path(__file__).with_name('wilcoxon.so').resolve()))
 f.libtest.run.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*6
 jobs=[i for i in range(len(f.jobs)) if not (f.OUT/'conditions'/f'{i:05}.npz').exists()]
 with f.POOL.Pool(f.WORKERS) as w:
  for n,_ in enumerate(w.imap_unordered(f.deg,jobs,chunksize=4)):
   if n%1000==0: print('DEG jobs finished',len(f.jobs)-len(jobs)+n+1,flush=True)
 print('DONE',flush=True)
