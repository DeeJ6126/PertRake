"""Build train/validation DMSO CSR shards and both pathway arms for the Tahoe VAE."""
from pathlib import Path
import json
import argparse
import multiprocessing as mp
import shutil

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy import sparse

from .pathway_ranking import BASE, FILES, RAW, ROOT, axis, prepare

OUT = ROOT / 'ProcessedData/tahoe_full_vae'
ROLES = ('train','validation')
COLS = ['plate','BARCODE_SUB_LIB_ID','genes','expressions']

def build_shard(i):
    records = []
    matrices = {role: [] for role in ROLES}
    metadata = {role: [] for role in ROLES}
    for path in FILES[i*16:i*16+16]:
        table = pq.read_table(path, columns=COLS, filters=[('drug','=','DMSO_TF')], use_threads=False)
        for batch in table.to_batches(max_chunksize=2048):
            obs = batch.select([0,1]).to_pandas()
            strata = np.full(len(obs), -1, np.int32)
            for plate, rows in obs.groupby('plate', observed=True).indices.items():
                ref = barcode_map.get(plate)
                if ref is not None:
                    strata[rows] = ref.reindex(obs.iloc[rows,1]).fillna(-1).to_numpy(np.int32)
            for role in ROLES:
                rows = np.flatnonzero((strata>=0) & (group_roles[strata]==role))
                if not len(rows): continue
                genes = batch.column(2).take(rows)
                expr = batch.column(3).take(rows)
                cols = token_map[genes.values.to_numpy()]
                counts = expr.values.to_numpy()
                keep = (cols>=0) & (counts>0)
                lengths = np.add.reduceat(keep, genes.offsets.to_numpy()[:-1], dtype=np.int32)
                matrix = sparse.csr_matrix((counts[keep].astype(np.int32),cols[keep],np.r_[0,lengths.cumsum()]),shape=(len(rows),len(axis)))
                matrix.sum_duplicates(); matrix.sort_indices()
                matrices[role].append(matrix)
                frame = obs.iloc[rows].copy()
                frame['stratum'] = strata[rows]
                metadata[role].append(frame)
    for role in ROLES:
        if not matrices[role]: continue
        x = sparse.vstack(matrices[role],format='csr')
        lib = np.asarray(x.sum(axis=1)).ravel()
        if np.any(lib<=0):raise ValueError(f'Empty library in {role} shard {i}')
        norm = np.log1p(x.data*np.repeat(10000/lib,np.diff(x.indptr))).astype('f4')
        prefix=OUT/role/f'{i:03}'
        np.savez(prefix.with_suffix('.npz'),indptr=x.indptr,indices=x.indices,counts=x.data,log1p_cp10k=norm,library_size=lib)
        obs = pd.concat(metadata[role],ignore_index=True)
        obs.to_parquet(prefix.with_suffix('.parquet'),index=False)
        records.append(dict(role=role,shard=i,rows=x.shape[0],nnz=x.nnz))
    return records

def make_masks():
    table, transpose = prepare()
    ranks=pd.read_csv(BASE/'pathways/ranked.csv').sort_values('rank')
    positions=pd.Index(table.pathway_id).get_indexer(ranks.pathway_id)
    assert len(positions)==881 and min(positions)>=0
    for k in (512,768):
        dest=OUT/f'P{k}';dest.mkdir(exist_ok=True)
        top=ranks.iloc[:k].copy()
        top.insert(0,'pathway_index',np.arange(k))
        top.to_csv(dest/'pathways.csv',index=False)
        mask=transpose.T.tocsr()[positions[:k]].astype(bool)
        sparse.save_npz(dest/'mask.npz',mask)
        weights=sparse.diags(1/top.matched.to_numpy())@mask
        sparse.save_npz(dest/'score_weights.npz',weights.astype('float32'))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    test=parser.parse_args().test
    if test:
        ROLES=('test',)
        OUT=OUT.parent/'tahoe_full_vae_test'
    for role in ROLES:(OUT/role).mkdir(parents=True,exist_ok=True)
    if not test: make_masks()
    shutil.copy2(BASE/'gene_axis_14000.csv',OUT/'genes.csv')
    groups=pd.read_csv(ROOT/'audits/dose_coverage/plate_counts.csv')
    triplets=pd.read_csv(ROOT/'audits/full_axis_split/condition_roles.csv')[['line','drug','ls']]
    groups=groups.query('n>=100 and dmso>=100').merge(triplets,on=['line','drug'])
    groups=groups[groups.ls.isin(ROLES)][['line','plate','ls','dmso']].drop_duplicates().sort_values(['ls','line','plate']).reset_index(drop=True)
    groups.index.name='stratum';groups.to_csv(OUT/'strata.csv')
    group_roles=groups.ls.to_numpy()
    d=ds.dataset(str(RAW/'metadata/obs_metadata.parquet')).to_table(columns=['plate','BARCODE_SUB_LIB_ID','cell_name'],filter=(ds.field('drug')=='DMSO_TF') & (ds.field('pass_filter')=='full')).to_pandas()
    d=d.merge(groups.reset_index().rename(columns={'line':'cell_name'}),on=['plate','cell_name'],validate='many_to_one')
    barcode_map={plate:frame.set_index('BARCODE_SUB_LIB_ID').stratum for plate,frame in d.groupby('plate')}
    token_map=np.full(int(pd.read_parquet(ROOT/'audits/gene_intersection/gene_metadata.parquet').token_id.max())+1,-1,np.int32)
    token_map[axis.token_id]=axis.gene_index
    records=[]
    with mp.get_context('fork').Pool(8) as pool:
        for n,res in enumerate(pool.imap_unordered(build_shard,range((len(FILES)+15)//16)),1):
            records.extend(res)
            if n%40==0:print('shards',n,flush=True)
    manifest=pd.DataFrame(records).sort_values(['role','shard'])
    totals=manifest.groupby('role').rows.sum().to_dict()
    expected={'test':312689} if test else {'train':1650465,'validation':241106}
    assert totals==expected,totals
    manifest.to_csv(OUT/'shards.csv',index=False)
    result=dict(stage='vae_inputs',status='complete',genes=len(axis),cells=totals,arms={'A':[512,512],'B':[768,256]},shards=manifest.groupby('role').size().to_dict())
    (OUT/'complete.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)

