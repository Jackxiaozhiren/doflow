# ADR 0003: 统计发现算法组合、先验优先级与无环约束

- 状态：已采纳（Phase 1）
- 日期：2026-12-06

## 背景

需要在纯 CPU、macOS/Linux、零付费依赖的条件下提供四种发现算法，并把可审计的领域先验与
人工锁定边融合进同一张 DAG。三套机制的能力边界不同，必须显式定义，不能靠一个“万能算法”。

## 决策

1. **算法分工**
   - PC / GES：基于条件独立与 BIC 的 CPDAG 输出，对噪声分布无要求；无向边保留在 `skeleton`，
     不强行定向，SHD 在骨架层面评估。
   - DirectLiNGAM：仅在非高斯噪声下使用（可识别）；高斯数据上的顺序不可识别，测试只量化误差，
     不宣称结构恢复正确。
   - NOTEARS：纯 NumPy + SciPy 实现，采用增广拉格朗日与 `tr(exp(W∘W)) - d = 0` 无环约束，
     不引入 PyTorch。
   - 商业数据常混用金额、计数、比率等异构量纲，`standardize=True`（默认）先中心化并按列标准差
     缩放，否则 L1 稀疏罚会偏向大量纲变量并让系数不可比；但学界关于 Varsortability
     （Reisach 等指出变量方差排序携带结构信息）提示标准化可能损失该信息，因此显式提供
     `standardize=False` 开关，并在 `metadata["standardize"]` 中记录本次选择以便审计。

2. **严格无环优先于 SHD 数字**。在四节点非高斯基准上，去掉 μ 更新的纯罚函数可把骨架 SHD
   从 2 降到 0，但阈值化后的图**存在环**；增广拉格朗日保证输出无环，代价是 SHD = 2。
   选择后者：下游识别（DoWhy）与估计（EconML）都以 DAG 为前提，输出有环图会造成更严重的
   静默错误。

3. **融合优先级**：`user_locked > llm_prior > statistical`。
   - 人工锁定边先安装；若锁定边自身成环，直接抛 `CycleError`——静默丢弃用户的显式指令更糟。
   - 统计边与先验边在候选时执行 Kahn 拓扑排序（O(V+E)）检测，成环则记录原因并丢弃。
   - 每条保留边携带 provenance；每条拒绝边携带机器可读原因（`forbidden_by_llm_prior`、
     `violates_temporal_tier`、`would_create_cycle`）。

4. **先验必须可审计**：`temporal_tiers`、`forbidden_edges`、`required_edges` 每条约束都要求
   不少于 8 字符的 rationale；先验中出现表中不存在的字段直接拒绝，避免模型幻觉污染图。

## 后果

- SHD/F1 是可复现的真实输出，包括算法能力边界（LiNGAM 在高斯数据上的局限、NOTEARS 的
  无环约束代价），不隐藏失败案例。
- 离线默认（`DOFLOW_LLM_PROVIDER=none`）完全不发起网络请求，先验为空，统计发现照常工作。
- 下一步 Phase 2 可直接使用 `HybridGraph` 的 DAG 做后门识别，无需再次防环。
