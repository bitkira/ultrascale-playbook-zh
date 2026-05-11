# Glossary

| English | Chinese | Note |
| --- | --- | --- |
| LLM | LLM | Keep abbreviation. |
| GPU cluster | GPU 集群 | Use consistently. |
| throughput | 吞吐量 | Training/system throughput. |
| GPU utilization | GPU 利用率 | Use for utilization metrics. |
| scaling experiment | 扩展实验 | Experiments over model/cluster scale. |
| distributed training | 分布式训练 | Use consistently. |
| memory usage | 显存占用 | In this book, memory usually refers to GPU memory during training. |
| compute efficiency | 计算效率 | Use consistently. |
| communication overhead | 通信开销 | Use consistently. |
| intra-node | 节点内 | Fast bandwidth. |
| inter-node | 节点间 | Slower bandwidth. |
| overlap communication with compute | 将通信与计算重叠 | Do not translate as vague "并行". |
| data parallelism | 数据并行 | DP. |
| tensor parallelism | 张量并行 | TP. |
| sequence parallelism | 序列并行 | SP. |
| pipeline parallelism | 流水线并行 | PP. |
| context parallelism | 上下文并行 | CP. |
| expert parallelism | 专家并行 | EP. |
| ZeRO | ZeRO | Keep original name. |
| kernel fusion | kernel fusion | Keep English for now; translate explanation as "kernel 融合" when needed. |
| activation recomputation | 激活重计算 | Recompute activations to reduce memory. |
| gradient accumulation | 梯度累积 | Use consistently. |
| micro batch size | 微批大小 | Keep variable `mbs` unchanged when present. |
| global batch size | 全局批大小 | Keep variable `gbs` unchanged when present. |
| benchmark | benchmark | Keep English noun where natural; otherwise "基准测试". |
| production ready code | 可用于生产的代码 | Avoid overstating as "生产级框架" unless source says so. |
| cheatsheet | 速查表 | Use for `cheatsheet`. |
| forward pass | 前向传播 | Use consistently. |
| backward pass | 反向传播 | Use consistently. |
| optimization step | 优化步骤 | Parameter update step. |
| batch size | batch size | Keep English term where it is the named hyperparameter; explain in Chinese context. |
| out-of-memory | 显存不足 | OOM. |
| optimizer step | optimizer step | Keep English phrase where tied to training accounting. |
