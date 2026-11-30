"""Train-only intersection counts, global HVG ranks and per-condition Wilcoxon tests."""
from pathlib import Path
from functools import lru_cache
import ast, ctypes, json, multiprocessing as mp, os, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse, special, stats
from numpy.lib.format import open_memmap
from skmisc.loess import loess

from .. import DEFAULT_ROOT
ROOT=DEFAULT_ROOT
OUT=ROOT/'features/v1'
CACHE=OUT/'cache'
SRC=ROOT/'RawData/Tahoe'
GENES=pd.read_csv(ROOT/'audits/gene_intersection/intersection.csv').sort_values('ensembl_id')
FILES=sorted((SRC/'full_expression').glob('train-*.parquet'))
N=len(GENES)
SEED=20261121
POOL=mp.get_context('fork')
WORKERS=int(os.environ.get('FEATURE_WORKERS',12))
ix=np.full(int(GENES.token_id.max())+100,-1,np.int32)
ix[GENES.token_id]=np.arange(N)
strata=pd.read_csv(ROOT/'audits/dose_coverage/plate_counts.csv')
roles=pd.read_csv(ROOT/'audits/full_axis_split/condition_roles.csv')
jobs=strata.query('n>=100 and dmso>=100').merge(roles.query('role=="train"')[['line','drug']],on=['line','drug'])
jobs=jobs.sort_values(['line','plate','drug','dose']).reset_index(drop=True)
# Controls include all qualifying training-line backgrounds, even when a background has no train drug.
controls=strata.query('n>=100 and dmso>=100').merge(roles[['line','drug','ls']].query('ls=="train"'),on=['line','drug'])[['line','plate','dmso']].drop_duplicates().sort_values(['line','plate']).reset_index(drop=True)
C=len(controls);G=C+len(jobs)
ctrl_idx={(r.line,r.plate):i for i,r in enumerate(controls.itertuples())}
jobs['control_id']=[ctrl_idx[k] for k in zip(jobs.line,jobs.plate)]
jobs['sample_n']=np.minimum.reduce([jobs.n,jobs.dmso,np.full(len(jobs),500)])
cap=np.r_[controls.dmso.clip(upper=1000),jobs.sample_n].astype(int)
def setup():
 global bad,keys
 from collections import defaultdict
 bad=defaultdict(set);keys={}
 jc={(r.plate,r.line,r.drug,r.dose):C+i for i,r in enumerate(jobs.itertuples())}
 for batch in pq.ParquetFile(SRC/'metadata/obs_metadata.parquet').iter_batches(batch_size=500000,columns=['plate','sample','cell_name','cell_line','drug','drugname_drugconc','pass_filter','BARCODE_SUB_LIB_ID'],use_threads=False):
  d=batch.to_pandas()
  for pl,df in d[d.pass_filter!='full'].groupby('plate',observed=True):bad[pl].update(df.BARCODE_SUB_LIB_ID)
  for pl,sm,line,cid,drug,spec in d.iloc[:,:6].drop_duplicates().itertuples(index=False,name=None):
   k=pl,sm,cid
   if k not in keys:
    z=float(ast.literal_eval(spec)[0][1])
    keys[k]=ctrl_idx.get((line,pl),-1) if z==0 else jc.get((pl,line,drug.strip(),z),-1)
def assign(i):
 b=pq.read_table(FILES[i],columns=['plate','sample','cell_line_id','BARCODE_SUB_LIB_ID'],use_threads=False).to_pandas()
 k=pd.MultiIndex.from_frame(b.iloc[:,:3]);u=k.unique()
 v=np.array([keys.get(x,-1) for x in u],np.int32)[u.get_indexer(k)]
 for pl,ind in b.groupby('plate',observed=True).indices.items():
  excluded=bad.get(pl,());v[ind[np.fromiter((x in excluded for x in b.iloc[ind,3]),bool,count=len(ind))]]=-1
 return i,v
def prepare_selection():
 setup()
 lengths=np.array([pq.ParquetFile(f).metadata.num_rows for f in FILES]);ends=np.r_[0,lengths.cumsum()]
 gids=np.empty(ends[-1],np.int32)
 with POOL.Pool(WORKERS) as p:
  for i,v in p.imap_unordered(assign,range(len(FILES))):gids[ends[i]:ends[i+1]]=v
 order=np.argsort(gids,kind='stable')
 bounds=np.searchsorted(gids,np.arange(G+1),sorter=order)
 assert np.array_equal(np.diff(bounds),np.r_[controls.dmso,jobs.n])
 take=np.empty(cap.sum(),np.int64);groups=np.repeat(np.arange(G,dtype=np.int32),cap);off=0
 for k,n in enumerate(cap):
  take[off:off+n]=np.random.default_rng(SEED+k).choice(order[bounds[k]:bounds[k+1]],n,replace=False);off+=n
 perm=np.argsort(take); take=take[perm];groups=groups[perm]
 np.save(CACHE/'groups.npy',groups)
 loc=np.searchsorted(take,ends)
 for i in range(len(FILES)):np.save(CACHE/f'{i}.rows.npy',(take[loc[i]:loc[i+1]]-ends[i]).astype(np.int32))
 np.save(CACHE/'bounds.npy',loc)
def extract(i):
 prefix=CACHE/str(i)
 if prefix.with_suffix('.lib.npy').exists():return
 rows=np.load(CACHE/f'{i}.rows.npy');chunks=[];libs=[];start=0
 for b in pq.ParquetFile(FILES[i]).iter_batches(batch_size=4096,columns=['genes','expressions'],use_threads=False):
  lo,hi=rows.searchsorted([start,start+len(b)]);ids=rows[lo:hi]-start;start+=len(b)
  if not len(ids):continue
  g=b.column(0).take(ids);v=b.column(1).take(ids)
  tokens=g.values.to_numpy();raw=v.values.to_numpy().astype(np.int32)
  raw[tokens<3]=0
  ptr=g.offsets.to_numpy();libs.append(np.add.reduceat(raw,ptr[:-1],dtype=np.int64))
  cols=ix[tokens];mask=(cols>=0)&(raw>0);nnz=np.add.reduceat(mask,ptr[:-1],dtype=np.int32)
  chunks.append(sparse.csr_matrix((raw[mask],cols[mask],np.r_[0,nnz.cumsum()]),shape=(len(ids),N)))
 m=sparse.vstack(chunks,format='csr') if chunks else sparse.csr_matrix((0,N),dtype=np.int32)
 for key,vec in [('v',m.data),('i',m.indices.astype(np.uint16)),('p',m.indptr),('lib',np.concatenate(libs) if libs else np.empty(0,int))]:
  path=prefix.with_suffix('.'+key+'.npy');tmp=path.with_suffix('.tmp.npy');np.save(tmp,vec);tmp.replace(path)
@lru_cache(maxsize=48)
def shard(i):
 def load(k):return np.load(CACHE/f'{i}.{k}.npy',mmap_mode='r')
 return sparse.csr_matrix((load('v'),load('i').astype(np.int32),load('p')),shape=(bounds[i+1]-bounds[i],N)),load('lib')
def fetch(k):
 rows=order[ends[k]:ends[k+1]];fi=np.searchsorted(bounds[1:],rows,side='right')
 pieces=[];libs=[]
 for a,b in zip(np.r_[0,np.where(np.diff(fi))[0]+1],np.r_[np.where(np.diff(fi))[0]+1,len(fi)]):
  i=fi[a];m,lib=shard(i);pos=rows[a:b]-bounds[i];pieces.append(m[pos]);libs.append(lib[pos])
 return sparse.vstack(pieces,format='csr'),np.concatenate(libs)
def common():
 global bounds,order,ends
 bounds=np.load(CACHE/'bounds.npy');groups=np.load(CACHE/'groups.npy');order=np.argsort(groups,kind='stable');ends=np.r_[0,cap.cumsum()]
def rank_hvg():
 # Seurat v3: batch-specific regularized SD and clipped normalized variance.
 # Rank the complete eligible set within each plate, then take the median rank.
 mats={k:fetch(k)[0] for k in range(C)}
 det=sum(np.asarray(m.getnnz(axis=0)) for m in mats.values());eligible=det>=10
 ranks=[];scores=[]
 for plate,ids in controls.groupby('plate').groups.items():
  m=sparse.vstack([mats[k] for k in ids],format='csr',dtype=np.float64)[:,eligible].tocsc();n=m.shape[0]
  sums=np.asarray(m.sum(axis=0)).ravel();ss=np.asarray(m.power(2).sum(axis=0)).ravel();mu=sums/n
  var=np.maximum(0,(ss-sums*mu)/(n-1));active=var>0
  curve=loess(np.log10(mu[active]),np.log10(var[active]),span=.3,degree=2);curve.fit()
  sd=np.ones_like(mu);sd[active]=10**(.5*curve.outputs.fitted_values)
  for j in np.flatnonzero(np.diff(m.indptr)):
   v=m.data[m.indptr[j]:m.indptr[j+1]];np.minimum(v,mu[j]+sd[j]*np.sqrt(n),out=v)
  score=(n*mu**2+np.asarray(m.power(2).sum(axis=0)).ravel()-2*mu*np.asarray(m.sum(axis=0)).ravel())/((n-1)*sd**2)
  scores.append(score);ranks.append(stats.rankdata(-score))
 x=GENES.copy().reset_index(drop=True);x['detected_train_controls']=det;x['eligible']=eligible;x['median_plate_rank']=np.nan;x['mean_normalized_variance']=np.nan
 x.loc[eligible,'median_plate_rank']=np.median(ranks,axis=0);x.loc[eligible,'mean_normalized_variance']=np.mean(scores,axis=0)
 x=x.sort_values(['median_plate_rank','mean_normalized_variance','ensembl_id'],ascending=[True,False,True]);x['rank']=pd.array([i+1 if good else None for i,good in enumerate(x.eligible)],dtype='Int64')
 x.to_csv(OUT/'hvg.csv',index=False)
 print('HVG complete',eligible.sum(),flush=True)
def split_values(k,n=None,seed=0):
 m,lib=fetch(k)
 if n is not None and n<len(lib):
  rows=np.random.default_rng(seed).choice(len(lib),n,replace=False);m=m[rows];lib=lib[rows]
 return m.multiply((10000/lib)[:,None]).tocsc()
def deg(j):
 path=OUT/'conditions'/f'{j:05}.npz'
 if path.exists():return
 k=C+j;n=cap[k];r=jobs.iloc[j];m=split_values(k);c=split_values(int(r.control_id),n,SEED+k)
 counts1=np.diff(m.indptr);counts2=np.diff(c.indptr);idx=np.flatnonzero(counts1+counts2>=10).astype(np.int32)
 means=[np.asarray(a.sum(axis=0)).ravel()[idx]/n for a in (m,c)]
 effect=np.log2((means[0]+.01)/(means[1]+.01))
 p=np.ones(len(idx))
 # Sparse, tie-corrected Mann-Whitney, with implicit zeros; log1p preserves ranks.
 libtest.run(n,len(idx),*[x.ctypes.data for x in (idx,m.indptr,m.data,c.indptr,c.data,p)])
 p=special.erfc(np.abs(p)/np.sqrt(2));q=stats.false_discovery_control(p)
 perm=np.lexsort((idx,q,-np.abs(effect),q>=.05))
 tmp=path.with_suffix('.partial.npz');np.savez_compressed(tmp,gene=idx[perm],logFC=effect[perm].astype('f4'),p=p[perm],q=q[perm]);tmp.replace(path)
if __name__=='__main__':
 CACHE.mkdir(parents=True,exist_ok=True);(OUT/'conditions').mkdir(exist_ok=True)
 genes=GENES.reset_index(drop=True);genes.index.name='gene';genes.to_csv(OUT/'genes.csv')
 jobs.index.name='job';jobs.to_csv(OUT/'jobs.csv');controls.to_csv(OUT/'control_strata.csv',index=False)
 if not (CACHE/'bounds.npy').exists():prepare_selection()
 print('sample selection',len(jobs),cap[:C].sum(),cap[C:].sum(),flush=True)
 with POOL.Pool(WORKERS) as w:
  for i,_ in enumerate(w.imap_unordered(extract,range(len(FILES)))):
   if i%400==0:print('extract',i,flush=True)
 common()
 if not (OUT/'hvg.csv').exists():rank_hvg()
 libtest=ctypes.CDLL(str(Path(__file__).with_name('wilcoxon.so')));libtest.run.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*6
 with POOL.Pool(WORKERS) as w:
  for i,_ in enumerate(w.imap_unordered(deg,range(len(jobs)))):
   if i%500==0:print('DEG',i,'/',len(jobs),flush=True)
 print('DONE',flush=True)
