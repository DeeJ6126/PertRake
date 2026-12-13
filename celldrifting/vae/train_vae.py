"""Formal DMSO VAE comparison on the frozen full-Tahoe gene and pathway axes."""
import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from .. import DEFAULT_ROOT
ROOT=DEFAULT_ROOT
sys.path.insert(0,str(ROOT))
from .layers import objective,nb_nll
from .base_common import alignment
from .base_model import MergedPathwayVAE
from .hardmask_model import HardMaskPathwayVAE, UnmaskedDenseVAE, mask_edge_sha256

DATA=ROOT/'ProcessedData/tahoe_full_vae'
RUN=Path(os.environ.get('CELLDRIFTING_VAE_AB_RUN', ROOT/'Runs/vae/ab_20261121'))
BATCH=2560
EPOCHS=30
PATIENCE=6
SEED=42
WIDTH_RUN=Path(os.environ.get('CELLDRIFTING_VAE_WIDTH_RUN', ROOT/'Runs/vae/width_20261122'))
WIDE_P512='P512_R512_E1024_D512'
FOLLOW_ARMS=('P768_R512','P768_score_skip','P768_K004')
# (first-layer rank, first hidden width, residual decoder hidden widths)
DEPTH_ARMS={
    'Dense2048_D512': (None,2048,[512]),
    'Rank1024_D512_1024': (1024,2048,[512,1024]),
    'Dense2048_D512_1024': (None,2048,[512,1024]),
    'Rank1024_D512_512': (1024,2048,[512,512]),
    'Dense1536_D512': (None,1536,[512]),
    'Dense1536_D512_512': (None,1536,[512,512]),
}
WIDTH_ARMS={'E1024_D256':(1024,256),'E512_D512':(512,512),'E1024_D512':(1024,512),
            'B_30plus20':(512,256),WIDE_P512:(1024,512)}

def store(path,obj,writer):
    tmp=path.with_suffix('.partial')
    writer(obj,tmp);os.replace(tmp,path)

def jsonfile(path,obj):
    store(path,obj,lambda data,p:p.write_text(json.dumps(data,indent=2)))

class ScoreSkipVAE(HardMaskPathwayVAE):
    def __init__(self, reference, directory):
        super().__init__(reference)
        stats=pd.read_csv(directory/'pathways.csv').sort_values('pathway_index')
        weights=sparse.load_npz(directory/'score_weights.npz').toarray().T
        self.register_buffer('score_weights',torch.tensor(weights,dtype=torch.float32))
        self.register_buffer('score_mean',torch.tensor(stats['mean'].values,dtype=torch.float32))
        self.register_buffer('score_std',torch.tensor(stats['std'].values,dtype=torch.float32))
        self.score_gain=torch.nn.Parameter(torch.zeros(self.pathways))

    def encode(self,counts):
        mu,lv=super().encode(counts)
        with torch.autocast(counts.device.type,enabled=False):
            expr=torch.log1p(counts.float()*(10000/counts.sum(1,keepdim=True).clamp_min(1)))
            score=(expr@self.score_weights-self.score_mean)/self.score_std
            pathway=mu[:,:self.pathways]+self.score_gain*score
        return torch.cat((pathway,mu[:,self.pathways:]),dim=1),lv

def build_model(c):
    if str(c.get('arm', '')).lower() == 'dense' or c.get('unmasked_dense'):
        return UnmaskedDenseVAE(c)
    mask_dir = c.get('mask_dir')
    directory = None
    if mask_dir:
        candidate = Path(mask_dir)
        probes = [
            candidate,
            DATA / candidate,
            DATA / candidate.name,
            ROOT / 'Runs' / candidate.name,
        ]
        if candidate.name == 'pertrake_mask_768':
            probes.extend([DATA / 'pertrake_mask_768', ROOT / 'Runs' / 'pertrake_mask_768'])
        for probe in probes:
            if (probe / 'mask.npz').exists():
                directory = probe
                break
        if directory is None:
            raise FileNotFoundError(
                f"Configured VAE mask_dir {mask_dir!r} was not found (checked {DATA} and {ROOT / 'Runs'}). "
                "Supply a matching mask directory via --vae-dir rather than falling back to a different mask."
            )
    else:
        directory = DATA / f"P{c['pathways']}"
    mask_arr = sparse.load_npz(directory / 'mask.npz').toarray()
    reference = MergedPathwayVAE(mask_arr, c)
    if c.get('score_skip'):
        model = ScoreSkipVAE(reference, directory)
    else:
        model = HardMaskPathwayVAE(reference)
    expected_sha = c.get('mask_sha256')
    if expected_sha is not None:
        actual_sha = mask_edge_sha256(model.member_indices)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Mask edge fingerprint mismatch for {directory}: expected {expected_sha[:12]}, got {actual_sha[:12]}"
            )
    return model

class Dataset:
    def __init__(self,role,directory=DATA):
        table=pd.read_csv(directory/'shards.csv').query('role==@role').sort_values('shard')
        self.size=int(table.rows.sum())
        nnz=int(table.nnz.sum())
        self.val=torch.empty(nnz,dtype=torch.int32,device='cuda')
        self.col=torch.empty_like(self.val)
        ptr=np.zeros(self.size+1,np.int64)
        self.library=torch.empty(self.size,device='cuda')
        strata=[]
        row=0;pos=0
        for record in table.itertuples():
            path=directory/role/f'{record.shard:03}'
            with np.load(path.with_suffix('.npz')) as f:
                end=row+record.rows;last=pos+record.nnz
                self.col[pos:last].copy_(torch.from_numpy(f['indices']))
                self.val[pos:last].copy_(torch.from_numpy(f['counts']))
                self.library[row:end].copy_(torch.from_numpy(f['library_size']))
                ptr[row+1:end+1]=pos+f['indptr'][1:].astype(np.int64)
            if role=='validation':strata.append(pd.read_parquet(path.with_suffix('.parquet'),columns=['stratum']).stratum.to_numpy())
            row=end;pos=last
        self.ptr=torch.from_numpy(ptr).cuda()
        if strata:
            mapping=pd.read_csv(directory/'strata.csv').set_index('stratum').line
            names,codes=np.unique(mapping.loc[np.concatenate(strata)].to_numpy(str),return_inverse=True)
            self.names=names.tolist();self.lines=torch.from_numpy(codes).cuda()
    def batch(self,rows):
        starts=self.ptr[rows];length=self.ptr[rows+1]-starts
        rr=torch.repeat_interleave(torch.arange(len(rows),device='cuda'),length)
        loc=torch.arange(len(rr),device='cuda')+(starts-length.cumsum(0)+length)[rr]
        counts=torch.zeros((len(rows),14000),device='cuda')
        counts[rr,self.col[loc].long()]=self.val[loc].float()
        return counts,self.library[rows,None]

@torch.inference_mode()
def validate(model,data):
    model.eval()
    sums=torch.zeros(len(data.names),dtype=torch.float64,device='cuda')
    rng=torch.Generator(device='cuda').manual_seed(71942)
    for start in range(0,data.size,512):
        rows=torch.arange(start,min(start+512,data.size),device='cuda')
        x,lib=data.batch(rows)
        with torch.autocast('cuda',torch.bfloat16):mu,lv=model.encode(x)
        loss=torch.zeros(len(rows),device='cuda')
        for _ in range(8):
            z=mu+(lv*.5).exp()*torch.randn(mu.shape,generator=rng,device='cuda')
            with torch.autocast('cuda',torch.bfloat16):p,theta,_,_=model.decode(z)
            loss+=nb_nll(x,lib*p,theta).mean(1)/8
        sums.index_add_(0,data.lines[rows],loss.double())
    vals=(sums/torch.bincount(data.lines)).cpu().tolist()
    return float(np.mean(vals)),dict(zip(data.names,vals))

def train(arm, *, output_dir=None, model_options=None):
    import fcntl
    follow=arm in FOLLOW_ARMS
    width_trial=arm in WIDTH_ARMS or arm in DEPTH_ARMS or follow
    epochs=50 if width_trial else EPOCHS
    rank,decoder_width=WIDTH_ARMS.get(arm,(512,256))
    rank,first_width,decoder_hidden=DEPTH_ARMS.get(arm,(rank,2048,[decoder_width]))
    run=Path(output_dir) if output_dir is not None else (WIDTH_RUN if width_trial else RUN)/arm
    run.mkdir(exist_ok=True,parents=True)
    lock=(run/'train.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    paths=512 if arm in ('A',WIDE_P512) else 768
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);torch.set_num_threads(2)
    c=dict(genes=14000,pathways=paths,residual_dim=1024-paths,encoder_hidden=[first_width,1024],encoder_first_rank=rank,
           residual_hidden=decoder_hidden,dropout=.1,leak_scale=0.,extra_posterior_noise_std=.05,residual_l2=.0001,
           offmask_l1=.001,seed=SEED,encoder_input='logcp10k',component_initialization_stream=True)
    if follow:
        parent=json.loads((WIDTH_RUN/'follow_parent.json').read_text())['arm']
        base=json.loads((WIDTH_RUN/parent/'config.json').read_text())
        for field in ('encoder_hidden','encoder_first_rank','residual_hidden'):
            c[field]=base[field]
        c.update(parent_arm=parent,score_skip=arm=='P768_score_skip',
                 residual_dim=512 if arm=='P768_R512' else 256)
    beta_res=.004 if arm=='P768_K004' else .008
    if model_options:
        c.update(model_options)
    model=build_model(c).cuda()
    weights=torch.from_numpy(sparse.load_npz(DATA/f'P{paths}/score_weights.npz').toarray().astype('f4')).cuda().T
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=1e-5,fused=True)
    continuation=arm=='B_30plus20'
    origin={'continued_from':str(RUN/'B'/'last.pt'),'lr_schedule':'epochs 1-30: original 30-epoch cosine; epochs 31-50: same steps of 50-epoch cosine as width arms'} if continuation else {}
    jsonfile(run/'config.json',dict(**c,**origin,epochs=epochs,patience=None if width_trial else PATIENCE,batch=BATCH,learning_rate=.01,beta_path=.0004,beta_res=beta_res,
             alignment_weight=1000,kl_warmup_steps=160,lr_warmup_steps=75,validation_draws=8,min_delta=1e-5,precision='bf16',params=sum(p.numel() for p in model.parameters())))
    print('loading formal training inputs',flush=True)
    data=Dataset('train');val=Dataset('validation');nstep=math.ceil(data.size/BATCH)
    best=float('inf');stale=0;first=1;step=0;history=[]
    resume=run/'last.pt'
    source=resume
    if continuation and not resume.exists():
        source=RUN/'B'/'last.pt'
        shutil.copyfile(RUN/'B'/'best.pt',run/'best.pt')
    if continuation or source.exists():
        ck=torch.load(source,map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        best,stale,step,first,history=ck['best'],ck['stale'],ck['step'],ck['epoch']+1,ck['history'];del ck
    for epoch in range(first,epochs+1):
        if not width_trial and stale>=PATIENCE:break
        model.train();tick=time.monotonic();torch.cuda.manual_seed(SEED+epoch)
        rows=torch.randperm(data.size,device='cuda',generator=torch.Generator(device='cuda').manual_seed(10000+epoch))
        for batch in rows.split(BATCH):
            step+=1
            t=(step-75)/(nstep*epochs-75)
            lr=.01*(.1+.9*step/75 if step<=75 else .1+.45*(1+math.cos(math.pi*t)))
            opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
            x,lib=data.batch(batch)
            with torch.autocast('cuda',torch.bfloat16):out=model(x)
            targets=torch.log1p(x/lib*10000)@weights
            warm=min(1,step/160);base,_=objective(model,x,out,.0004*warm,beta_res*warm)
            al,_=alignment(out['m'][:,:paths],targets);loss=base+1000*al
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step()
            if step==1 or step%25==0:
                jsonfile(run/'status.json',dict(phase='training',epoch=epoch,step=step,steps_per_epoch=nstep,loss=float(loss.detach()),seconds_into_epoch=time.monotonic()-tick))
        jsonfile(run/'status.json',dict(phase='validation',epoch=epoch,step=step))
        score,by_line=validate(model,val)
        if not math.isfinite(score):raise FloatingPointError('nonfinite validation NLL')
        if score<best-1e-5:
            best=score;stale=0
            store(run/'best.pt',dict(model=model.state_dict(),config=c,epoch=epoch,validation_nll=score),torch.save)
        else:stale+=1
        history.append(dict(epoch=epoch,step=step,nll=score,by_line=by_line,elapsed=time.monotonic()-tick))
        store(resume,dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,epoch=epoch,history=history,best=best,stale=stale),torch.save)
        jsonfile(run/'history.json',history);print(epoch,step,score,flush=True)
    jsonfile(run/'status.json',dict(phase='complete',step=step,best=best,epochs=len(history)))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('arm',choices=['A','B',*WIDTH_ARMS,*DEPTH_ARMS,*FOLLOW_ARMS]);train(parser.parse_args().arm)
