"""Write the DMSO and drug-response validation comparison for the overnight fits."""
import json
from pathlib import Path
import pandas as pd
from .train_vae import DEPTH_ARMS, WIDTH_RUN

records=[]
for arm in ['E1024_D512','P512_R512_E1024_D512',*DEPTH_ARMS]:
    result=json.loads((WIDTH_RUN/f'{arm}.scores.json').read_text())
    for role in ['train','validation']:
        metrics=result[role]
        records.append(dict(arm=arm,parameters=result['parameters'],best_epoch=result['epoch'],split=role,
                            **{k:metrics[k] for k in ['cells','nll','cell_rmse','population_rmse']}))
df=pd.DataFrame(records)
df.to_csv(WIDTH_RUN/'depth_dmso_scores.csv',index=False)
effects=pd.read_csv(WIDTH_RUN/'depth_panel/effect_summary.csv')
report=df.query("split=='validation'").merge(effects,on='arm',validate='one_to_one').sort_values('nll')
report.to_csv(WIDTH_RUN/'depth_validation_scores.csv',index=False)
header='''# VAE 架构验证结果

六个新结构与两组已有宽模型，均训练 50 轮。按验证 DMSO NLL 选权重。DMSO 列基于 6 条验证细胞系的全部 241,106 个细胞。单细胞 RMSE 使用 log1p CP10k，群体 RMSE 使用 CP10k。

扰动重建使用四种验证任务的固定抽样面板。每项选 6 条细胞系，每条选一种药的三个剂量，共 72 个条件。每个条件使用 100 个扰动细胞和 100 个同板同系 DMSO。药效为两组平均 CP10k 的差，在训练阶段确定的 4,000 个 DEG 上计算。幅度比为重建与实测药效向量的长度比，1 为最佳。结果按条件等权平均。

| 结构 | 参数/M | 最佳轮 | 验证 NLL ↓ | 单细胞 RMSE ↓ | 群体 RMSE ↓ | 药效 RMSE ↓ | 幅度比 →1 |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for r in report.itertuples():
    header+=f'| {r.arm} | {r.parameters/1e6:.2f} | {r.best_epoch} | {r.nll:.5f} | {r.cell_rmse:.4f} | {r.population_rmse:.4f} | {r.effect_rmse:.4f} | {r.amplitude_ratio:.3f} |\n'
(WIDTH_RUN/'depth_results.md').write_text(header,encoding='utf-8')
print('ALL_RESULTS_READY',flush=True)
