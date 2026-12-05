# Figure 6 | Biological response and external drug generalization

**a**, Mechanism-of-action retrieval among held-out cell-line responses, including scaffold-disjoint retrieval. **b**, Cell-cycle shifts in 5,762 new-line conditions. For each model and draw, 256 predicted cells were assigned to S or G2/M using the same pool-matched gene-score protocol. Changes relative to DMSO are expressed in percentage points. Errors and correlations were calculated within each run and averaged over the three draws and three checkpoints. Fingerprint-NN uses the same three draws. Confidence intervals resample drug parents with paired bootstrap weights across models and runs.

| Model | Phase MAE, all (pp) | Phase MAE, top quartile (pp) | S shift r | G2/M shift r |
|---|---:|---:|---:|---:|
| pertrake | 3.39 | 4.39 | 0.554 | 0.677 |
| pertrake_no_post_ipf | 3.54 | 4.52 | 0.531 | 0.653 |
| pertrake_smooth_ipf | 9.57 | 9.65 | 0.584 | 0.523 |
| fingerprint_nn | 3.69 | 4.98 | 0.455 | 0.566 |
| cellflow | 3.46 | 5.09 | 0.371 | 0.488 |
| prnet | 19.09 | 18.23 | 0.283 | 0.440 |
| state_st_6k | 9.47 | 8.65 | 0.209 | 0.318 |

**c**, Dose-response recovery across Hallmark programs and generalization regimes. **d**, Cross-line ranking of pathway responses. **e**, Accuracy on target-linked Reactome pathways defined from Open Targets annotations. Panels a, c, d and e use predictions from three training checkpoints for the learned comparators. **f**, Independently retrained sci-Plex3 benchmark with nine unseen drugs, three cell lines and four doses (108 conditions); intervals describe condition-level resampling and training-seed dispersion.
