# 可行性实验结果（CPU，单个随机种子）

> **Written by Claude**，2026-10-20。在 Claude 的临时容器里跑（4 核 CPU，无 GPU）。模型设置：hidden 64，3 层，dropout 0.5，Adam lr 5e-3，最多 200 epoch，patience 50，按 val AP 选最好的 epoch。数据划分用 GraphLand 的 RH（随机 50/25/25）。指标：test AP（GraphLand 官方指标），括号里是 ROC-AUC。**只跑了 seed 0，没有标准差**；很多组跑满 200 epoch，还没有完全收敛。正式结果需要在 Colab GPU 上多种子重跑。

| 模型 | residual | BN | tolokers-2 AP (AUC) | artnet-exp AP (AUC) |
|---|---|---|---|---|
| GCN |  |  | 0.555 (0.822) | 0.447 (0.807) |
| GCN | ✓ |  | 0.617 (0.855) | 0.473 (0.822) |
| GCN |  | ✓ | 0.573 (0.827) | 0.455 (0.809) |
| GCN | ✓ | ✓ | 0.648 (0.868) | 0.488 (0.830) |
| GraphSAGE |  |  | 0.591 (0.846) | 0.467 (0.815) |
| GraphSAGE | ✓ |  | 0.584 (0.843) | 0.493 (0.828) |
| GraphSAGE |  | ✓ | 0.607 (0.855) | 0.478 (0.828) |
| GraphSAGE | ✓ | ✓ | 0.605 (0.850) | 0.501 (0.833) |
| GAT |  |  | 0.557 (0.812) | 0.423 (0.794) |
| GAT | ✓ |  | 0.616 (0.861) | 0.486 (0.826) |
| GAT |  | ✓ | 0.521 (0.797) | 0.434 (0.801) |
| GAT | ✓ | ✓ | 0.634 (0.865) | 0.502 (0.829) |
| MLP（不用图） | ✓ | ✓ | 0.477 (0.770) | 0.440 (0.821) |
| 梯度提升树（不用图） | | | 0.447 (0.762) | 0.434 (0.818) |

## 初步结论
1. residual 和 BN 一起用，在 6 个（模型，数据集）组合里有 5 个是最好的。唯一的例外是 tolokers-2 上的 GraphSAGE，四种设置都在 0.58–0.61 之间。
2. 单独加一个技巧时，residual 的提升比 BN 大（6 组里有 5 组如此，例外同样是 tolokers-2 上的 GraphSAGE）。GAT 在 tolokers-2 上只加 BN 反而变差（0.557 → 0.521）。
3. 加了 residual 的 GNN 全部超过两个不用图的对照组（MLP、只用原始特征的梯度提升树），说明图结构在这两个数据集上有用。但不加技巧的 GAT 在 artnet-exp 上（0.423）不如 MLP（0.440）。注意：GraphLand 论文里最强的树模型用了邻居聚合特征（LightGBM-NFA），我们这里还没做，正式实验应该补上。

原始记录：`results/feasibility-results.jsonl`（每行一组实验）。

## 改进方案快速验证（2026-10-20 晚，CPU）

基准：GCN + residual + BN（hidden 64，3 层，lr 5e-3，最多 200 epoch），按 val AP 选 epoch。表中是 test AP，格式为 种子 0 / 种子 1。

| 方案 | tolokers-2 | artnet-exp |
|---|---|---|
| 基准 | 0.635 / 0.634 | 0.483 / 0.489 |
| (a) NFA 特征输入（邻居特征的 mean/max/min 拼接到原始特征） | 0.624 / 0.628 | 0.476 / — |
| (b) C&S（默认参数） | 0.473 / 0.474 | 0.413 / — |
| (b') C&S，在 val 上搜索 48 组 (α_correct, α_smooth, 层数) | 没有一组在 val 上超过基准 | 同左 |
| **(c) stacking**：5 折 out-of-fold 的梯度提升树概率作为 1 维额外输入特征 | **0.637 / 0.635** | **0.513 / 0.496** |

结论：只有 stacking 在两个数据集、两个种子上都不比基准差。它在 artnet-exp 上平均高 0.018（+0.030 / +0.007），在 tolokers-2 上基本持平（+0.002 / +0.001）。NFA 和 C&S 都没有用；C&S 假设邻居标签相似，这两张图不满足。正式实验要用 5 个种子并调参后再下结论。代码：`code/improve_nfa_cs.py`、`code/improve_stack_cs_tuned.py`。原始记录：`results/improvement-check.jsonl`。
