# DoFlow offline benchmark summary

Mode: offline; datasets: asia_like, sachs_like, nonlinear_cate, lalonde_like, hidden_confounding, pricing_scm, marketing_scm; seeds: 20261211, 20261212, 20261213

| Method | Skel SHD | Dir SHD | F1 | ATE err | 95% cov | PEHE | Spearman | RV_q | sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| discovery:ges | 2.57 | 2.71 | 0.611 | 0.000 | — | 0.000 | 0.000 | 0.000 | 0.01 |
| discovery:hybrid | 1.57 | 1.71 | 0.826 | 0.000 | — | 0.000 | 0.000 | 0.000 | 0.00 |
| discovery:lingam | 2.43 | 5.00 | 0.432 | 0.000 | — | 0.000 | 0.000 | 0.000 | 0.02 |
| discovery:notears | 3.57 | 5.00 | 0.442 | 0.000 | — | 0.000 | 0.000 | 0.000 | 0.76 |
| discovery:notears_raw | 2.00 | 6.57 | 0.106 | 0.000 | — | 0.000 | 0.000 | 0.000 | 1.20 |
| discovery:pc | 3.29 | 3.43 | 0.516 | 0.000 | — | 0.000 | 0.000 | 0.000 | 0.00 |
| estimation:causal_forest | 0.00 | 0.00 | 0.000 | 0.524 | 0.57 | 0.920 | 0.295 | 0.440 | 0.26 |
| estimation:dr_learner | 0.00 | 0.00 | 0.000 | 0.016 | 1.00 | 0.043 | 1.000 | 0.361 | 0.01 |
| estimation:linear_dml | 0.00 | 0.00 | 0.000 | 0.527 | 0.57 | 0.875 | 0.278 | 0.440 | 0.01 |

LLM comparison rows are not generated in offline mode; no external model was called.
