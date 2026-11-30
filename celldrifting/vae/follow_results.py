"""Choose the matched 768+256 control, then merge DMSO and perturbation scores."""
import json
import sys

import pandas as pd
from .train_vae import DEPTH_ARMS, FOLLOW_ARMS, WIDTH_RUN, jsonfile

def choose():
    scores=pd.read_csv(WIDTH_RUN/'depth_validation_scores.csv')
    eligible=scores[scores.arm.isin(['E1024_D512',*DEPTH_ARMS])]
    best=eligible.sort_values(['effect_rmse','nll','parameters']).iloc[0]
    jsonfile(WIDTH_RUN/'follow_parent.json',dict(arm=best.arm,effect_rmse=best.effect_rmse,
        nll=best.nll,rule='Minimum validation effect RMSE among 768+256 depth candidates and existing wide control; ties: NLL, parameters'))
    print('BASE_SELECTED',best.arm,flush=True)

def summarize():
    parent=json.loads((WIDTH_RUN/'follow_parent.json').read_text())['arm']
    earlier=pd.read_csv(WIDTH_RUN/'depth_dmso_scores.csv')
    records=[]
    for arm in FOLLOW_ARMS:
        s=json.loads((WIDTH_RUN/f'{arm}.scores.json').read_text())
        for split in ('train','validation'):
            metrics=s[split]
            records.append(dict(arm=arm,parameters=s['parameters'],best_epoch=s['epoch'],split=split,
                         **{k:metrics[k] for k in ['cells','nll','cell_rmse','population_rmse']}))
    dmso=pd.concat([earlier,pd.DataFrame(records)],ignore_index=True)
    dmso.to_csv(WIDTH_RUN/'all_dmso_scores.csv',index=False)
    files=['effect_by_condition.csv','follow_effect_by_condition.csv']
    effects=pd.concat([pd.read_csv(WIDTH_RUN/'depth_panel'/f) for f in files],ignore_index=True)
    effects.to_csv(WIDTH_RUN/'all_effect_by_condition.csv',index=False)
    grouped=effects.groupby('arm')[['effect_rmse','amplitude_ratio']].mean()
    table=dmso.query("split=='validation'").merge(grouped,on='arm',validate='one_to_one').sort_values('effect_rmse')
    table.to_csv(WIDTH_RUN/'all_validation_scores.csv',index=False)
    text=f'''# VAE 验证结果

三项后续消融的共同对照为 **{parent}**。相同种子、从头训练 50 轮，每组按验证 DMSO NLL 选 checkpoint。R512 仅扩残差维度，score_skip 仅增加 768 个通路直连系数，K004 仅将残差 KL 系数减半。

按固定 72 个验证条件上的药效 RMSE 排列。幅度比以 1 为最佳。DMSO 指标覆盖全部六条验证细胞系。训练与验证原始分见 all_dmso_scores.csv，逐条件药效见 all_effect_by_condition.csv。

| 结构 | 参数/M | 最佳轮 | NLL ↓ | 单细胞 RMSE ↓ | 群体 RMSE ↓ | 药效 RMSE ↓ | 幅度比 →1 |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
    for r in table.itertuples():
        text+=f'| {r.arm} | {r.parameters/1e6:.2f} | {r.best_epoch} | {r.nll:.5f} | {r.cell_rmse:.4f} | {r.population_rmse:.4f} | {r.effect_rmse:.4f} | {r.amplitude_ratio:.3f} |\n'
    (WIDTH_RUN/'all_results.md').write_text(text,encoding='utf-8')
    print('ALL_FOLLOW_RESULTS_READY',flush=True)

if __name__=='__main__':
    {'choose':choose,'summarize':summarize}[sys.argv[1]]()
