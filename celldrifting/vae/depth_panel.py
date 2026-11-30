"""Fixed held-out drug-response reconstruction panel for the six architecture fits."""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

from .. import DEFAULT_ROOT
from .train_vae import RUN as AB_RUN, WIDTH_RUN
ROOT = DEFAULT_ROOT
RUN = WIDTH_RUN
OUT = RUN / 'depth_panel'
RAW = ROOT / 'RawData/Tahoe'
AXIS = ROOT / 'ProcessedData/tahoe_full_vae'
BASELINE = 'E1024_D512'
SEED = 42
N = 100
KEY = ['plate','line','drug','dose']


def prepare():
    OUT.mkdir(exist_ok=True)
    roles = pd.read_csv(ROOT / 'audits/full_axis_split/condition_roles.csv')
    counts = pd.read_csv(ROOT / 'audits/dose_coverage/plate_counts.csv')
    eligible = counts.query('n>=100 and dmso>=100').merge(
        roles[roles.role.str.startswith('validation_')][['line','drug','role']], on=['line','drug'])
    rng = np.random.default_rng(SEED)
    chosen = []
    for role, frame in eligible.groupby('role'):
        pairs = frame.groupby(['line','drug']).dose.nunique()
        pairs = pairs[pairs == 3].reset_index()
        for line in rng.choice(sorted(pairs.line.unique()), 6, replace=False):
            drug = rng.choice(sorted(pairs.loc[pairs.line == line,'drug']))
            for dose, options in frame[(frame.line == line) & (frame.drug == drug)].groupby('dose'):
                chosen.append(options.iloc[rng.integers(len(options))])
    panel = pd.DataFrame(chosen).reset_index(drop=True)
    panel.to_csv(OUT/'conditions.csv',index=False)
    controls = panel[['plate','line']].drop_duplicates().assign(drug='DMSO_TF',dose=0.)
    groups = pd.concat([panel[KEY], controls],ignore_index=True)
    groups['group'] = np.arange(len(groups))
    bar = 'BARCODE_SUB_LIB_ID'
    parts = []
    lookup = groups[['plate','line','drug']].drop_duplicates()
    meta = pq.ParquetFile(RAW/'metadata/obs_metadata.parquet')
    for batch in meta.iter_batches(batch_size=300000,columns=['plate','cell_name','drug','drugname_drugconc',bar,'pass_filter']):
        frame = batch.to_pandas().rename(columns={'cell_name':'line'})
        frame = frame.loc[frame.pass_filter=='full'].copy()
        frame['drug'] = frame.drug.astype(str).str.strip()
        part = frame.merge(lookup,on=['plate','line','drug'])
        if len(part): parts.append(part)
    obs = pd.concat(parts,ignore_index=True)
    doses = {s:float(ast.literal_eval(s)[0][1]) for s in obs.drugname_drugconc.unique()}
    obs['dose'] = obs.drugname_drugconc.map(doses).astype(float)
    sampled = obs.merge(groups,on=KEY).groupby('group',group_keys=False).sample(n=N,random_state=SEED)
    if sampled.group.nunique() != len(groups):
        raise ValueError('Missing panel group in metadata')
    sampled = sampled.sort_values(['group',bar]).reset_index(drop=True)
    sampled.to_parquet(OUT/'cells.parquet',index=False)
    wanted = {p:pd.Series(f.index.to_numpy(),index=f[bar]) for p,f in sampled.groupby('plate')}
    tokens = pd.Index(pd.read_csv(AXIS/'genes.csv').sort_values('gene_index').token_id)
    coords, rows = [], []
    for path in sorted((RAW/'full_expression').glob('train-*.parquet')):
        f = pq.ParquetFile(path)
        for g in range(f.num_row_groups):
            ids = f.read_row_group(g,columns=['plate',bar],use_threads=False).to_pandas()
            for plate, ix in ids.groupby('plate',observed=True).indices.items():
                if plate not in wanted: continue
                dest = wanted[plate].reindex(ids.iloc[ix][bar]).to_numpy()
                keep = np.isfinite(dest)
                if not keep.any(): continue
                sub = f.read_row_group(g,columns=['genes','expressions'],use_threads=False).take(ix[keep])
                genes = sub['genes'].combine_chunks()
                c = tokens.get_indexer(genes.values.to_numpy())
                v = sub['expressions'].combine_chunks().values.to_numpy()
                ok = (c>=0)&(v>0)
                lengths = np.add.reduceat(ok,genes.offsets.to_numpy()[:-1],dtype=np.int32)
                rows.append(sparse.csr_matrix((v[ok],c[ok],np.r_[0,lengths.cumsum()]),shape=(int(keep.sum()),len(tokens))))
                coords.extend(dest[keep].astype(int))
    if sorted(coords) != list(range(len(sampled))): raise ValueError('Panel barcode mismatch')
    sparse.save_npz(OUT/'counts.npz',sparse.vstack(rows,format='csr')[np.argsort(coords)])
    print('PANEL_READY',len(panel),len(sampled),flush=True)


def evaluate(follow=False, early=False):
    import torch
    from .train_vae import DEPTH_ARMS, FOLLOW_ARMS, build_model
    torch.set_num_threads(2)
    panel = pd.read_csv(OUT/'conditions.csv')
    cells = pd.read_parquet(OUT/'cells.parquet')
    counts = sparse.load_npz(OUT/'counts.npz')
    axis = pd.read_csv(AXIS/'genes.csv').sort_values('gene_index')
    deg = axis.selection.str.startswith('DEG').to_numpy()
    groups = cells.drop_duplicates('group').set_index(KEY)['group']
    metrics = []
    arms = FOLLOW_ARMS if follow else [BASELINE,'P512_R512_E1024_D512',*DEPTH_ARMS]
    if early:
        arms = ['A','B','B_30plus20','E1024_D256','E512_D512']
    for arm in arms:
        folder = AB_RUN if arm in ('A','B') else RUN
        ck = torch.load(folder/arm/'best.pt',weights_only=False,map_location='cpu')
        c = ck['config']
        model = build_model(c).cuda().eval()
        model.load_state_dict(ck['model'])
        obs, pred = {}, {}
        with torch.inference_mode():
            for group, ix in cells.groupby('group').indices.items():
                x = torch.tensor(counts[ix].toarray(),device='cuda',dtype=torch.float32)
                obs[group] = (x * (10000/x.sum(1,keepdim=True))).mean(0).cpu().numpy()[deg]
                with torch.autocast('cuda',torch.bfloat16):
                    mu,_ = model.encode(x)
                    proportions = model.decode(mu)[0]
                pred[group] = (10000*proportions.float().mean(0)).cpu().numpy()[deg]
        for row in panel.itertuples():
            i = groups[row.plate,row.line,row.drug,row.dose]
            j = groups[row.plate,row.line,'DMSO_TF',0.]
            actual, recon = obs[i]-obs[j],pred[i]-pred[j]
            metrics.append(dict(arm=arm,role=row.role,line=row.line,plate=row.plate,drug=row.drug,dose=row.dose,
                effect_rmse=np.sqrt(np.mean((recon-actual)**2)),amplitude_ratio=np.linalg.norm(recon)/np.linalg.norm(actual)))
    df = pd.DataFrame(metrics)
    prefix='early_' if early else ('follow_' if follow else '')
    df.to_csv(OUT/(prefix+'effect_by_condition.csv'),index=False)
    df.groupby('arm')[['effect_rmse','amplitude_ratio']].mean().to_csv(OUT/(prefix+'effect_summary.csv'))


if __name__ == '__main__':
    {'prepare':prepare,'evaluate':evaluate,'follow':lambda:evaluate(True),'early':lambda:evaluate(early=True)}[sys.argv[1]]()
