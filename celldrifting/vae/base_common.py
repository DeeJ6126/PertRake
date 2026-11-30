"""Portable stage1 contracts, balanced sampling, model creation and recovery."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_key,'1')
if os.name=='nt':os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import contextlib,copy,ctypes,gc,json,math,random,shutil,sys,time
from pathlib import Path
from .. import DEFAULT_ROOT
ROOT=DEFAULT_ROOT
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from .layers import objective,kl_dimensions,nb_nll
from .base_model import MergedPathwayVAE,clip_gradients_like_legacy

NAME='VAE_six_lines_architecture_20261025'
RUN=Path(os.environ.get('CELLDRIFTING_VAE_BASE_RUN',ROOT/'Runs'/NAME))
DATA=Path(os.environ.get('SRTP_VAE_SIX_INPUTS',RUN/'inputs'))
RECOVERY=RUN/'_recovery'
LINES=['A549','HT-29','SW480','C32','A-172','BT-474']
JOBS=('A_P512_R512_D256_s42','B_P512_R512_D512_s42',
      'C_P728_R296_D256_s42','D_P728_R296_D512_s42')

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.partial')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def row_batches(rows,size):
    for start in range(0,len(rows),size):yield rows[start:start+size]
def load_config(job):
    if Path(job).name!=job:raise ValueError('Job must be a directory name')
    return read_json(RUN/job/'config.json')
def contract(c):
    meta=read_json(DATA/'manifest.json');p=int(c['pathways'])
    return dict(version='six_lines_hvg_deg_20261025_stage1_v1',
        gene_ids=meta['gene_ids'],pathway_ids=meta['pathway_ids'][:p],
        train_ids=meta['train_ids'],validation_ids=meta['validation_ids'],
        pathway_parameterization='single_raw_complementary_v1',
        count_scale='integer_G_UMI',encoder_scale='log1p_10000_C_over_L_G')

def base_config(job,p,r,h):
    return dict(job=job,stage=1,seed=42,genes=11839,pathways=p,residual_dim=r,
        encoder_hidden=[2048,1024],encoder_residual_blocks=0,residual_hidden=[h],
        dropout=.1,leak_scale=.0001,extra_posterior_noise_std=.05,offmask_l1=.001,residual_l2=.0001,
        encoder_input='logcp10k',component_initialization_stream=True,
        initialization='shared_parameter_streams_and_global728_pathways_v1',
        beta_pathway=.0004,beta_residual=.008,kl_warmup_epochs=20,kl_warmup_updates=160,
        alignment_weight=1000.,learning_rate=.01,weight_decay=1e-5,gradient_clip=5.,
        batch_size=2560,physical_batch=2560,eval_batch_size=512,precision='bf16',
        max_epochs=150,min_epochs=30,patience=20,min_delta_per_gene=1e-5,best_start_epoch=20,
        warmup_updates=75,lr_floor_fraction=.1,max_optimizer_steps=1200,updates_per_cycle=8,
        checkpoint_interval_epochs=5,validation_mc_draws=8,validation_mc_seed=71942,
        final_mc_seeds=[62261022,62261023,62261024],final_mc_draws_per_seed=8,
        perturbation_mc_draws=8,perturbation_mc_seed=20261025,
        data_recipe='DMSO_only',split='default',
        selection='equal-line/equal-plate validation expected eight-draw NB NLL per gene')

def make_model(c,device='cpu',mask=None):
    seed_all(c['seed'])
    if mask is None:mask=sp.load_npz(DATA/f"mask_P{c['pathways']}.npz").toarray().astype(np.float32)
    assert mask.shape==(c['pathways'],c['genes'])
    model=MergedPathwayVAE(mask,c)
    if c.get('initialization')=='shared_parameter_streams_and_global728_pathways_v1':
        modules=dict(model.named_modules())
        with torch.no_grad():
            for name,param in model.named_parameters():
                semantic_name='encoder.0.bias' if name=='encoder.0.factor_out.bias' else name
                stream=c['seed']+100000+sum((i+1)*ord(ch) for i,ch in enumerate(semantic_name))
                gen=torch.Generator().manual_seed(stream)
                if name=='W_pathway':
                    full=torch.empty((728,c['genes']))
                    torch.nn.init.xavier_uniform_(full,gain=.5,generator=gen)
                    param.copy_(full[:c['pathways']]);del full
                elif name=='bias':param.zero_()
                elif name=='log_theta':param.normal_(generator=gen)
                else:
                    parent,field=name.rsplit('.',1);module=modules[parent]
                    if isinstance(module,torch.nn.LayerNorm):
                        param.fill_(1 if field=='weight' else 0)
                    elif isinstance(module,torch.nn.Linear):
                        inputs=c['genes'] if name=='encoder.0.factor_out.bias' else module.in_features
                        bound=1/math.sqrt(inputs);param.uniform_(-bound,bound,generator=gen)
                        if name=='encoder.0.factor_out.weight':param.mul_(math.sqrt(3))
    return model.to(device)

def load_bundle(split='default',config=None):
    c=config
    manifest=read_json(DATA/'manifest.json')
    if not manifest['passed']:raise RuntimeError('Prepared stage1 data not verified')
    tr=sp.load_npz(DATA/'dmso_train_counts.npz').tocsr()
    va=sp.load_npz(DATA/'dmso_validation_counts.npz').tocsr()
    counts=sp.vstack([tr,va],format='csr')
    obs=pd.concat([pd.read_parquet(DATA/'dmso_train_obs.parquet'),pd.read_parquet(DATA/'dmso_validation_obs.parquet')],ignore_index=True)
    assert obs.vae_role.iloc[:len(tr.indptr)-1].eq('train').all()
    assert obs.vae_role.iloc[len(tr.indptr)-1:].eq('validation').all()
    p=int(c['pathways'])
    return dict(counts=counts,obs=obs,
        splits={'train':np.arange(tr.shape[0]),'validation':np.arange(tr.shape[0],counts.shape[0])},
        scores=np.load(DATA/f'scores_P{p}.npy',mmap_mode='r'),paths=np.arange(p))

def epoch_order(bundle,c,generator):
    ids=bundle['splits']['train'];obs=bundle['obs'].iloc[ids]
    groups=[ids[np.asarray(v,dtype=np.int64)] for v in obs.groupby(['cell_line','plate'],sort=True,observed=True).indices.values()]
    b=c['batch_size'];q,rem=divmod(b,len(groups));order=[]
    rotation=int(torch.randint(len(groups),(1,),generator=generator))
    for batch in range(c['updates_per_cycle']):
        extra={(rotation+batch*rem+i)%len(groups) for i in range(rem)}
        picked=[group[torch.randint(len(group),(q+(j in extra),),generator=generator).numpy()] for j,group in enumerate(groups)]
        selected=np.concatenate(picked);selected=selected[torch.randperm(len(selected),generator=generator).numpy()]
        order.append(selected)
    return np.concatenate(order)

def alignment(mean,scores):
    a=mean.float()-mean.float().mean(0);b=scores.float()-scores.float().mean(0)
    use=b.square().mean(0)>1e-8
    if not bool(use.any()):return mean.sum()*0,0
    denom=(a.square().mean(0).clamp_min(1e-8)*b.square().mean(0).clamp_min(1e-8)).sqrt()
    corr=((a*b).mean(0)/denom).clamp(-1,1)
    return 1-corr[use].mean(),int(use.sum())
def rate_for(step,c):
    if step<=c['warmup_updates']:return c['learning_rate']*(.1+.9*step/c['warmup_updates'])
    t=min(1,(step-c['warmup_updates'])/max(1,c['max_optimizer_steps']-c['warmup_updates']))
    return c['learning_rate']*(c['lr_floor_fraction']+(1-c['lr_floor_fraction'])*.5*(1+math.cos(math.pi*t)))
def amp(c,device):
    return torch.autocast('cuda',dtype=torch.bfloat16) if torch.device(device).type=='cuda' and c['precision']=='bf16' else contextlib.nullcontext()
def tensor_batch(counts,rows,device):
    x=torch.from_numpy(np.asarray(counts[np.asarray(rows)].toarray(),np.float32))
    if torch.device(device).type=='cuda':x=x.pin_memory()
    return x.to(device,non_blocking=True)

@contextlib.contextmanager
def file_lock(path,blocking=True):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            f.seek(0);f.write(b'0');f.flush();f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|(0 if blocking else fcntl.LOCK_NB))
        try:yield
        finally:
            if os.name=='nt':f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)
def disk_guard(path,extra=0):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(path).free<3*2**30+extra:raise RuntimeError('Disk reserve exceeded: '+str(path))
def atomic_torch_save(value,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.partial');torch.save(value,temp);temp.replace(path)
def cpu_snapshot(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def cpu_optimizer_snapshot(optimizer):
    def clone(v):
        if torch.is_tensor(v):return v.detach().cpu().clone()
        if isinstance(v,dict):return {k:clone(x) for k,x in v.items()}
        if isinstance(v,list):return [clone(x) for x in v]
        if isinstance(v,tuple):return tuple(clone(x) for x in v)
        return copy.deepcopy(v)
    return clone(optimizer.state_dict())
def capture_rng(generator):
    return dict(python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],shuffle_rng=generator.get_state())
def restore_rng(cp,generator):
    random.setstate(cp['python_rng']);np.random.set_state(cp['numpy_rng']);torch.set_rng_state(cp['torch_rng'])
    if cp['cuda_rng'] and torch.cuda.is_available():torch.cuda.set_rng_state_all(cp['cuda_rng'])
    generator.set_state(cp['shuffle_rng'])
def paired_metrics(a,b):
    ac=a-a.mean(-1,keepdims=True);bc=b-b.mean(-1,keepdims=True)
    return dict(tv=.5*np.abs(a-b).sum(-1),cp10k_rmse=10000*np.sqrt(np.mean((a-b)**2,-1)),
        correlation=(ac*bc).sum(-1)/np.maximum(1e-30,np.sqrt((ac*ac).sum(-1)*(bc*bc).sum(-1))),
        logcp10k_rmse=np.sqrt(np.mean((np.log1p(10000*a)-np.log1p(10000*b))**2,-1)))
