"""Rank fixed-axis Reactome pathway activities using all eligible training controls."""
from pathlib import Path
import multiprocessing as mp
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy import sparse

from .. import DEFAULT_ROOT
ROOT = DEFAULT_ROOT
BASE = ROOT/'features/v1'
OUT = BASE/'pathways'
RAW = ROOT/'RawData/Tahoe'
FILES = sorted((RAW/'full_expression').glob('train-*.parquet'))
axis = pd.read_csv(BASE/'gene_axis_14000.csv').sort_values('gene_index')
strata = pd.read_csv(BASE/'control_strata.csv')
out_names = ['pathway_id','name','members','matched','coverage']
def prepare():
    pos = dict(zip(axis.gene_symbol,axis.gene_index))
    unique = {}
    for ln in (OUT/'ReactomePathways.gmt').read_text().splitlines():
        name,pid,*genes = ln.split('\t')
        if not pid.startswith('R-HSA'): continue
        members=set(genes)
        cols=tuple(sorted(pos[g] for g in members if g in pos))
        coverage=len(cols)/len(members)
        if len(cols)>=5 and coverage>=.5:
            unique.setdefault(cols,[]).append((pid,name,len(members),len(cols),coverage))
    rows=[];r=[];c=[]
    for i,(cols,candidates) in enumerate(unique.items()):
        ordered=sorted(candidates,key=lambda x:(-x[-1],x[0]))
        rows.append([*ordered[0], '|'.join(x[0] for x in ordered[1:])])
        r.extend([i]*len(cols));c.extend(cols)
    tab=pd.DataFrame(rows,columns=out_names+['aliases'])
    mask=sparse.csr_matrix((np.ones(len(c)),(r,c)),shape=(len(tab),len(axis)))
    return tab,(sparse.diags(1/tab.matched.to_numpy())@mask).T.tocsr()

def moments(chunk):
    result={}
    for f in FILES[chunk*16:chunk*16+16]:
        tab=pq.read_table(f,filters=[('drug','=','DMSO_TF')],columns=['plate','BARCODE_SUB_LIB_ID','genes','expressions'],use_threads=False)
        for b in tab.to_batches(max_chunksize=2048):
            if not len(b): continue
            obs=b.select([0,1]).to_pandas()
            lab=np.full(len(obs),-1,np.int32)
            for plate,ids in obs.groupby('plate',observed=True).indices.items():
                pool=control_ids.get(plate)
                if pool is not None:
                    lab[ids]=pool.reindex(obs.iloc[ids,1]).fillna(-1).to_numpy(np.int32)
            selected=np.flatnonzero(lab>=0)
            if not len(selected): continue
            g=b.column(2).take(selected);v=b.column(3).take(selected)
            ptr=g.offsets.to_numpy();col=token_map[g.values.to_numpy()];raw=v.values.to_numpy()
            keep=(col>=0)&(raw>0)
            nnz=np.add.reduceat(keep,ptr[:-1],dtype=np.int32)
            x=sparse.csr_matrix((raw[keep].astype('f8'),col[keep],np.r_[0,nnz.cumsum()]),shape=(len(selected),len(axis)))
            lib=np.asarray(x.sum(axis=1)).ravel()
            if (lib<=0).any():raise ValueError('Empty gene-axis library')
            x.data*=np.repeat(10000/lib,nnz);np.log1p(x.data,out=x.data)
            y=(x@weights).toarray()
            for k in np.unique(lab[selected]):
                yy=y[lab[selected]==k]
                if k not in result:result[k]=np.zeros((3,len(table)))
                result[k][0]+=len(yy);result[k][1]+=yy.sum(axis=0);result[k][2]+=np.einsum('ij,ij->j',yy,yy)
    return result

if __name__=='__main__':
    table,weights=prepare()
    token_map=np.full(max(pd.read_parquet(ROOT/'audits/gene_intersection/gene_metadata.parquet').token_id)+1,-1,np.int32)
    token_map[axis.token_id]=axis.gene_index
    d=ds.dataset(str(RAW/'metadata/obs_metadata.parquet')).to_table(columns=['plate','cell_name','BARCODE_SUB_LIB_ID'],filter=(ds.field('drug')=='DMSO_TF') & (ds.field('pass_filter')=='full')).to_pandas()
    d=d.merge(strata.reset_index().rename(columns={'line':'cell_name'}),on=['cell_name','plate'],validate='many_to_one')
    control_ids={p:df.set_index('BARCODE_SUB_LIB_ID')['index'] for p,df in d.groupby('plate')}
    assert all(x.index.is_unique for x in control_ids.values())
    del d
    sums=np.zeros((len(strata),3,len(table)))
    chunks=(len(FILES)+15)//16
    with mp.get_context('fork').Pool(8) as pool:
        for i,res in enumerate(pool.imap(moments,range(chunks))):
            for k,v in res.items():sums[k]+=v
            if i%25==0:print(i+1,'/',chunks,flush=True)
    n=sums[:,0,0]
    assert np.array_equal(n,strata.dmso) and int(n.sum())==1650465
    means=sums[:,1]/n[:,None];v=sums[:,2]/n[:,None]-means**2
    lines=[np.array(idx) for idx in strata.groupby('line').indices.values()]
    mu=np.array([means[idx].mean(axis=0) for idx in lines])
    table['mean']=mu.mean(axis=0)
    table['between_lines']=mu.var(axis=0)
    table['between_plates_within_line']=np.mean([means[idx].var(axis=0) for idx in lines],axis=0)
    table['within_plate']=np.mean([v[idx].mean(axis=0) for idx in lines],axis=0)
    table['variance']=table[['between_lines','between_plates_within_line','within_plate']].sum(axis=1)
    table['std']=np.sqrt(table.variance);table['eligible']=table['std']>1e-4
    table=table.sort_values(['variance','coverage','pathway_id'],ascending=[False,False,True])
    table.insert(0,'rank',np.arange(1,len(table)+1));table.to_csv(OUT/'ranked.csv',index=False)
    print('DONE',len(table),table.eligible.sum(),int(n.sum()),flush=True)
