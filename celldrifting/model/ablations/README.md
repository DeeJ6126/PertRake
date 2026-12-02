# Ablated & Superseded Architecture Modules (`celldrifting.model.ablations`)

> **架构边界声明**：本子包存放**已通过消融实验退役的旧版 / 探索性模块**，保留目的为：① 复现论文 Fig. 4 架构消融（其中 `B1a Pathway-FiLM` 的端到端训练/评测脚本另存档于 `archive_v1_celldrifting_drifting_7view/code_snapshot/remote_probes/probe_b1_pathway_film.py`，本子包提供标准 `PathwayFiLMModulator` 类定义与配置往返）；② 兼容加载早期 v1 `.pt` 权重。**当前冻结的精简主架构（`celldrifting/model/{pop_head,train_pop,infer}.py`）在默认训练和推理中不会导入本子包内的任何模块。**

| 模块 | 原角色 | 参数量 | 退役依据（3-seed 7-View 底座 `test_locked` 核验） | 现行精简替代 |
| :--- | :--- | :---: | :--- | :--- |
| `drifting_net.py` / `train_drifting.py` | v1 Stage 2 单步条件 Drifting 传输（`AnchoredDriftingNet`） | `8.13M` | 在 7-View 底座上相对关闭 Drifting（Option 0）仅 `+0.007`（`63.378` vs `63.371`），7/8 均值指标差异 `≤ 1e-5` | **直接移除**（由 `Pathway-VAE` DMSO 解码 + `Calibrated Poisson-IPF` 承担单细胞分布生成） |
| `pathway_film.py` | Route B 探索 `B1a/B1b Pathway-FiLM` 潜空间调制（端到端探针见归档目录） | `2.36M` | 在 7-View 底座上相对 Option 0 仅 `+0.037`（`63.408` vs `63.371`），7/8 均值指标差异 `≤ 1e-5`（`macro SWD -0.97%`，`combo SWD -1.89%`），`B1b` 在 OOD 过拟合 | **直接移除** |
| `drug_kernel.py` | 多视角分子核岭回归先验（Route B/C） | 非参数 | 无核先验的 `route_a` (`StructuredPopResponseNet + AsymmetricBasalGate`，即目录 `pop_C3_a_plus_basal` 实测 `model_type='route_a'`) 已构成最终单模型底座，无需额外核先验 | **直接移除** |
| `route_b_pop.py` | Route B `KernelHybridPopNet` | ~`15M` | 被无核先验的 `StructuredPopResponseNet + AsymmetricBasalGate` 替代 | `pop_head.StructuredPopResponseNet` |
| `route_c_pop.py` | Route C `UnifiedCellDriftingPopNet`（多视角核先验 + 分位数） | ~`18M` | 被更简洁的无核先验 `StructuredPopResponseNet`（`route_a` + `ecfp4_count` + `drug_only_rank=64` + `AsymmetricBasalGate`）替代；7-View 双簇自举详情见 `archive_v1_celldrifting_drifting_7view/scores/V1_BENCHMARK_AND_ABLATION_SCORES.md` | `pop_head.StructuredPopResponseNet` |
