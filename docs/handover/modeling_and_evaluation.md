# CellDrifting 建模与评测说明

[文档索引](../index.md) · [项目概览](project_overview.md) · [数据与预处理](data_and_preprocessing.md) · [正式划分与评分协议](../../Runs/Tahoe_full_axis_split_20261121/划分与评分协议.md)

## 1. 定版 VAE 接口

默认 VAE 为 `Dense2048_D512`（40.24M 参数，14,000 输入基因，768 通路 + 256 残差 = 1,024 维潜变量），候选小模型为 `E1024_D512`（28.00M）。加载接口位于 `celldrifting.data.encode.load_vae` 与 `celldrifting.model.load_frozen_vae`，严格按保存配置恢复权重，支持通过 `CELLDRIFTING_VAE_CKPT` 或 `--vae-ckpt` 指定路径。

```python
from celldrifting.model import load_frozen_vae

vae = load_frozen_vae("/path/to/Dense2048_D512/best.pt", vae_dir="/path/to/ProcessedData/tahoe_full_vae", device="cuda")
# torch.inference_mode() 下，vae.encode(counts.cuda()) 返回 (mean, logvar)
```

## 2. CellDrifting 两阶段架构

1. **阶段一：群体响应锚点网络（`celldrifting.model.route_c_pop.UnifiedCellDriftingPopNet`）**
   - 融合多视角分子表征、多视角分子核先验（`drug_kernel.py`）、细胞系 DMSO 潜变量矩/分位数与基础表达门控，预测目标条件下的群体基因表达均值及潜空间锚点偏移。
   - 权重加载支持向后兼容已训练的 `route_a` / `route_b` / `route_c` checkpoint，且在 `kernel_prior_path` 跨机迁移时自动回退检索 `ProcessedData/tahoe_full_gen/summaries/` 同名文件。
2. **阶段二：单步条件 Drifting 传输（`celldrifting.model.drifting_net.AnchoredDriftingNet`）**
   - 固定群体锚点后，从同条件 DMSO 细胞潜分布出发，经单步多温度 Drifting 传输匹配实测单细胞潜分布，再经冻结 VAE 解码并执行 IPF 群体均值校准输出单细胞 CP10K 预测。

## 3. 统一评测协议 `v2-2a`

官方评测入口位于 `celldrifting.evaluation`：
- 每条件预测 **256 个细胞**，固定三轮抽样种子 `71042 / 71043 / 71044` 评分后取平均；
- 四项任务（`new_drug`、`new_line`、`combo`、`double_new`）**等权（各 0.25）**汇总为综合分；
- 单任务包含 8 项指标：群体 `log1p MAE`、64 维 PCA `SWD`、前 50 DEG `log1p RMSE`、剂量差分 `RMSE`、DEG 方向准确率、药物特异性 Pearson、细胞系特异性 Pearson 与药物辨识度 `drug_pds`；
- 所有误差类指标以同条件官方协议基线（匹配 DMSO + 训练集平均药效）为参照换算为 `100B/(B+E)`。

## 4. 对比基线与 `--split` 切换

全部 5 类对比模型集中维护在 [celldrifting/baselines/](../../celldrifting/baselines/README.md)：
- 覆盖全 4 任务：`Fingerprint-NN`、`PRnet`、`STATE-ST`（`6k` 主结果 + `96k` 伴随对照）；
- 仅适用已知细胞系 2 任务（`new_drug`、`combo`，其余任务及补充子集严格屏蔽为 `N/A`）：`chemCPA v2`、`PerturbNet–Morgan`。
- CellDrifting 推理模块（`celldrifting.model.infer`）与全部基线推理入口统一通过 `--split validation|test_locked` 切换验证集与锁定测试集，默认均为 `validation`，且训练数据流默认 `allow_test=False` 严防测试集泄漏。
