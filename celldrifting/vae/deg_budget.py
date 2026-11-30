"""Rank extra genes using training-only differential expression summaries."""
from pathlib import Path
import numpy as np
import pandas as pd

from .. import DEFAULT_ROOT
base=DEFAULT_ROOT/'features/v1'
out=base/'budget';out.mkdir(exist_ok=True)
genes=pd.read_csv(base/'genes.csv')
hvg=pd.read_csv(base/'hvg.csv').set_index('ensembl_id')
genes['hvg_rank']=genes.ensembl_id.map(hvg['rank'])
roles=pd.read_csv(base.parents[1]/'audits/full_axis_split/condition_roles.csv')
jobs=pd.read_csv(base/'jobs.csv').merge(roles.query("role=='train'")[['line','drug','parent_group']],validate='many_to_one')
parents=sorted(jobs.parent_group.unique()); pid={p:i for i,p in enumerate(parents)}
P,G=len(parents),len(genes)
# One background is a line, dose and plate; count once per parent and background.
common=np.zeros((P,G),np.uint16)
hits=np.zeros((2,P,G),np.uint16)
best=np.zeros((2,P,G),np.float32);second=np.zeros_like(best)
amplitude=np.zeros((P,G),np.float32)
for step,(_,bg) in enumerate(jobs.groupby(['line','dose','plate'])):
    grouped=list(bg.groupby('parent_group'));rows=len(grouped)
    fc=np.zeros((rows,G),np.float32);valid=np.zeros((rows,G),bool);sig=np.zeros_like(valid)
    for i,(parent,same) in enumerate(grouped):
        counts=np.zeros(G,np.int16)
        for job in same.job:
            with np.load(base/'conditions'/f'{job:05}.npz') as data:
                ix=data['gene'];v=data['logFC']
                fc[i,ix]+=v;counts[ix]+=1;sig[i,ix]|=data['q']<.05
        valid[i]=counts>0
        fc[i]/=np.maximum(counts,1)
    total=fc.sum(0,dtype=np.float64);den=valid.sum(0)
    for i,(parent,_) in enumerate(grouped):
        j=pid[parent];v=fc[i];ok=sig[i]&(np.abs(v)>=.5)
        common[j]+=ok;amplitude[j]=np.maximum(amplitude[j],np.where(ok,np.abs(v),0))
        delta=v-(total-v)/np.maximum(den-1,1)
        for side,sgn in enumerate((1,-1)):
            val=sgn*delta
            take=ok&(den>=11)&(val>=1)&(sgn*v>0)
            value=np.where(take,val,0).astype('f4')
            hits[side,j]+=take
            second[side,j]=np.maximum(second[side,j],np.minimum(best[side,j],value))
            best[side,j]=np.maximum(best[side,j],value)
    if step%200==0:print('backgrounds',step,flush=True)
breadth=(common>0).sum(0);repeated=(common>=2).sum(0)
side=second.argmax(0);specific=second.max(0)
support=np.take_along_axis(hits,side[None],axis=0)[0]
driver=specific.argmax(0);idx=np.arange(G);names=np.array(parents)
genes['responsive_parents']=breadth;genes['repeat_response_parents']=repeated
genes['mean_parent_peak_abs_lfc']=amplitude.sum(0)/np.maximum(1,breadth)
genes['specific_repeated_contrast']=specific.max(0);genes['specific_parent']=np.where(specific.max(0)>0,names[driver],'')
genes['specific_support_contexts']=np.where(specific.max(0)>0,support[driver,idx],0)
genes['specific_supported_parents']=(specific>0).sum(0)
ex=genes[~genes.hvg_rank.le(10000)].copy()
a=ex[ex.responsive_parents>=2].sort_values(['responsive_parents','repeat_response_parents','mean_parent_peak_abs_lfc','ensembl_id'],ascending=[False,False,False,True])
b=ex[ex.specific_repeated_contrast>0].sort_values(['specific_repeated_contrast','specific_support_contexts','ensembl_id'],ascending=[False,False,True])
for name,x in [('common',a),('specific',b)]:x.to_csv(out/(name+'_rank.csv'),index=False)
# Equal slots, skipping overlaps; fixes one nested candidate order for all budgets.
iters=[iter(a.gene),iter(b.gene)];seen=set();seq=[]
for i in range(4000):
    j=i%2
    k=next((x for x in iters[j] if x not in seen),None)
    if k is None:
        j=1-j;k=next((x for x in iters[j] if x not in seen),None)
    if k is None:break
    seen.add(k);seq.append((k,['common','specific'][j]))
selected=genes.set_index('gene').loc[[k for k,_ in seq]].reset_index()
selected['route']=[s for _,s in seq];selected['extra_rank']=np.arange(1,len(seq)+1)
selected.to_csv(out/'extra_rank.csv',index=False)
records=[]
for budget in (2000,3000,4000):
    sub=selected.head(budget);ix=sub.gene.to_numpy();sp=sub[sub.route=='specific'];cm=sub[sub.route=='common']
    sc=(specific[:,ix]>0).sum(1);com=(common[:,ix]>0).sum(1)
    records.append(dict(budget=budget,actual=len(sub),common_parent_coverage=sum(com>0),specific_parent_coverage=sum(sc>0),specific_ge10=sum(sc>=10),median_specific_genes=np.median(sc),p10_specific_genes=np.quantile(sc,.1),top_specific_parent_count=sp.specific_parent.nunique(),common_tail_parents=cm.responsive_parents.iloc[-1],specific_tail_contrast=sp.specific_repeated_contrast.iloc[-1],specific_tail_support_median=sp.specific_support_contexts.tail(100).median()))
pd.DataFrame(records).to_csv(out/'budgets.csv',index=False)
print(pd.DataFrame(records).to_string(index=False),flush=True)
# Within-line detection among the very same DMSO cells used to rank HVGs.
ctrl=pd.read_csv(base/'control_strata.csv')
window=genes[genes.hvg_rank.between(10001,13000)].copy()
tally=[];plates=[];totals=[]
for line,subset in ctrl.groupby('line'):
    n=0;det=np.zeros(G,np.int64);rep=np.zeros(G,int)
    for k in subset.index:
        p=base/'cache/by_group'/str(k)
        c=len(np.load(p.with_suffix('.lib.npy'),mmap_mode='r'))
        v=np.bincount(np.load(p.with_suffix('.i.npy'),mmap_mode='r'),minlength=G)
        n+=c;det+=v;rep+=(v>=max(3,.01*c))
    tally.append(det);plates.append(rep);totals.append(n)
tally=np.array(tally);freq=tally/np.array(totals)[:,None]
for threshold in (.01,.05):
    strong=(tally>=10)&(freq>=threshold)&(np.array(plates)>=2)
    window['lines_'+str(threshold)]=strong[:,window.gene].sum(0)
window['already_extra_3000']=window.gene.isin(selected.head(3000).gene)
window.to_csv(out/'hvg_window.csv',index=False)
print(window.groupby(window.hvg_rank>12000).agg(n=('gene','size'),supported1=('lines_0.01',lambda x:(x>0).sum()),supported5=('lines_0.05',lambda x:(x>0).sum())).to_string(),flush=True)
print('DONE',flush=True)
