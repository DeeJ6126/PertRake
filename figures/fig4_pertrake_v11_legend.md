# Figure 4 | PertRake component analysis

**a**, Four held-out tasks. Component ablations use identical data, evaluation draws and scoring hierarchies. Points give changes in differential-expression error, dose-response error, line specificity and single-cell SWD.

**b**, Distribution error across quintiles of observed perturbation strength. Comparisons to PertRake are paired by condition. The raw-control variants use empirical DMSO expression as the starting distribution.

**c**, Gene mean–variance curves and per-cell exact-zero fractions for 5,562 new-drug conditions. Each of three checkpoints (42, 43, 44) generated 256 cells per condition in each of three draws (71042, 71043, 71044). Each draw contributed its own distribution statistics. These were averaged within checkpoint and then across checkpoints. Mean–variance diagnostics use per-condition log1p(CP10K) moments, the common observed mean >0.01 gene mask, and the original mean-expression bins.

| Model | Variance correlation | Variance MAE | Mean zero fraction |
|---|---:|---:|---:|
| pertrake | 0.9991 | 0.0153 | 0.7645 |
| no_post_ipf | 0.9991 | 0.0133 | 0.9481 |
| perturbnet_morgan | 0.9982 | 0.0162 | 0.9451 |
| prnet | 0.9871 | 0.1528 | 0.4497 |
| chemcpa_v2 | 0.9869 | 0.1540 | 0.4509 |
| state_st_6k | 0.8486 | 0.1898 | 0.9163 |

**d**, Stage-0 pathway-masked and dense VAEs evaluated on basal and downstream expression readouts. The degree-matched random-mask analysis is retained in Extended Data.
