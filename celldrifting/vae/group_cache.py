"""Place sampled cells of the same condition together for repeated control lookups."""
from . import features as f
import numpy as np, os
from pathlib import Path
from scipy import sparse
from functools import lru_cache
from time import time
import multiprocessing as mp
D=f.CACHE/'by_group';D.mkdir(exist_ok=True)
B=96
def build():
 bounds=np.load(f.CACHE/'bounds.npy');groups=np.load(f.CACHE/'groups.npy')
 if not (D/'buckets.ok').exists():
  files=[[(D/f'{b}.{n}').open('wb') for n in ('g','len','lib','v','i')] for b in range(B)]
  for i in range(len(f.FILES)):
   if bounds[i]==bounds[i+1]:continue
   pre=f.CACHE/str(i)
   p,v,idx,lib=[np.load(pre.with_suffix('.'+s+'.npy'),mmap_mode='r') for s in ('p','v','i','lib')]
   g=groups[bounds[i]:bounds[i+1]];order=np.argsort(g,kind='stable')
   m=sparse.csr_matrix((v,idx.astype(np.int32),p),shape=(len(g),f.N))[order]
   g=g[order];bucket=g*B//f.G;edges=np.r_[0,np.flatnonzero(np.diff(bucket))+1,len(g)]
   for lo,hi in zip(edges[:-1],edges[1:]):
    arr=[g[lo:hi],np.diff(m.indptr[lo:hi+1]),lib[order[lo:hi]],m.data[m.indptr[lo]:m.indptr[hi]],m.indices[m.indptr[lo]:m.indptr[hi]].astype('uint16')]
    for a,h in zip(arr,files[bucket[lo]]):h.write(a.tobytes())
   if i%400==0:print('grouping shard',i,flush=True)
  for bucket in files:
   for h in bucket:h.close()
  (D/'buckets.ok').touch()
 for b in range(B):
  if (D/f'{b}.done').exists():continue
  def read(n,dt):return np.memmap(D/f'{b}.{n}',dtype=dt,mode='r')
  g=read('g','i4');lib=read('lib','i8');ptr=np.r_[0,np.cumsum(read('len','i4'),dtype='int64')]
  x=sparse.csr_matrix((read('v','i4'),read('i','u2').astype('i4'),ptr),shape=(len(g),f.N))
  order=np.argsort(g,kind='stable');edges=np.r_[0,np.flatnonzero(np.diff(g[order]))+1,len(g)]
  for lo,hi in zip(edges[:-1],edges[1:]):
   rows=order[lo:hi];k=g[rows[0]];m=x[rows];pre=D/str(k)
   np.save(pre.with_suffix('.v.npy'),m.data);np.save(pre.with_suffix('.i.npy'),m.indices.astype('u2'));np.save(pre.with_suffix('.p.npy'),m.indptr);np.save(pre.with_suffix('.lib.npy'),lib[rows])
  (D/f'{b}.done').touch()
  if b%10==0: print('buckets',b,flush=True)
def fetch(k):
 pre=D/str(k)
 def rd(s):return np.load(pre.with_suffix('.'+s+'.npy'),mmap_mode='r')
 lib=rd('lib');return sparse.csr_matrix((rd('v'),rd('i').astype('i4'),rd('p')),shape=(len(lib),f.N)),lib
if __name__=='__main__':
 build()
 print('ready',flush=True)
