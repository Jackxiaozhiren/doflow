# DoFlow offline benchmark summary

Mode: offline; datasets: asia_like, sachs_like, nonlinear_cate, lalonde_like, hidden_confounding, pricing_scm, marketing_scm; seeds: 20261211, 20261212, 20261213

## Why the estimation rows are grouped

- DRLearner requires a binary treatment and therefore ran only on `nonlinear_cate` (Unconfounded Binary). LinearDML and CausalForestDML ran on all seven datasets, including the deliberate hidden-confounding stress test. Their coverage and ATE error must not be averaged into the same row.
- `RV_q` is identical across estimators by construction: one linear adjustment fit per dataset/seed supplies the sensitivity value, independent of the downstream estimator.
- The hidden-confounding row reports bias, RV and an RV-only traffic-light alert rate separately; it is excluded from unconfounded ATE averages.
- Offline `Hybrid (Temporal Prior)` uses only generic treatment-before-outcome direction constraints, never the true DAG edges. LLM priors are a separate mode.

## Unconfounded Binary

| Estimator | N_datasets | ATE err / Bias | 95% cov | PEHE | Spearman | RV_q | RV_q,alpha | Alert hit | sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| causal_forest | 1 | 0.015 | 1.00 | 0.253 | 0.981 | 0.361 | 0.329 | 0.00 | 0.18 |
| dr_learner | 1 | 0.016 | 1.00 | 0.043 | 1.000 | 0.361 | 0.329 | 0.00 | 0.01 |
| linear_dml | 1 | 0.002 | 1.00 | 0.122 | 1.000 | 0.361 | 0.329 | 0.00 | 0.01 |

## Unconfounded Continuous

| Estimator | N_datasets | ATE err / Bias | 95% cov | PEHE | Spearman | RV_q | RV_q,alpha | Alert hit | sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| causal_forest | 5 | 0.612 | 0.60 | 1.117 | 0.217 | 0.367 | 0.353 | 0.40 | 0.22 |
| linear_dml | 5 | 0.619 | 0.60 | 1.083 | 0.189 | 0.367 | 0.353 | 0.40 | 0.01 |

## Hidden-Confounded Stress Test

| Estimator | N_datasets | ATE err / Bias | 95% cov | PEHE | Spearman | RV_q | RV_q,alpha | Alert hit | sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| causal_forest | 1 | 0.596 | 0.00 | 0.602 | 0.000 | 0.884 | 0.880 | 0.00 | 0.13 |
| linear_dml | 1 | 0.590 | 0.00 | 0.591 | 0.000 | 0.884 | 0.880 | 0.00 | 0.00 |

## Structure discovery

| Algorithm | N_datasets | Skel SHD | Dir SHD | F1 | sec |
| --- | --- | --- | --- | --- | --- |
| ges | 7 | 2.57 | 2.71 | 0.611 | 0.01 |
| hybrid_temporal | 7 | 3.00 | 3.00 | 0.629 | 0.00 |
| lingam | 7 | 2.43 | 5.00 | 0.432 | 0.02 |
| notears | 7 | 3.57 | 5.00 | 0.442 | 0.63 |
| notears_raw | 7 | 2.00 | 6.57 | 0.106 | 1.01 |
| pc | 7 | 3.29 | 3.43 | 0.516 | 0.00 |

LLM comparison rows are not generated in offline mode; no external model was called.
