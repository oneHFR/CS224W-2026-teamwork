# CS224W 小组项目：完整交付计划

> **Written by Claude**，2026-10-20，供小组讨论用。这是 Claude 写的计划，不是课程文件；如果和官方说明、Ed 或 Gradescope 有冲突，以官方为准。
> proposal 正文在团队仓库 `oneHFR/CS224W-2026-teamwork` 的 `proposal/proposal.tex`（已同步 Overleaf），由 3-Teamwork-Paperwork 线程维护；本文件只写 milestone 和最终交付。

---

## 0. 一句话题目

**Do simple tricks make classic GNNs strong on real industrial graphs?**
用 Luo et al.（NeurIPS 2024）提出的三个简单技巧（residual、normalization、dropout），在它没有测过的 GraphLand 工业图（NeurIPS 2025 D&B）上检验"经典 GNN 是强 baseline"这个结论是否成立，并分析哪些技巧、在哪些图、对哪类节点最有用。

- 赛道：**Project 1（Real-world application，博客 + Colab）**
- 得分逻辑：赛道 1 要求"创新或完整分析"二选一；本项目走**完整分析**（多模型对比 + 系统 ablation + 分组误差分析），见项目说明 §1。

## 1. 交付物、截止时间、分值

| 阶段 | 截止（PT） | 占总成绩 | 交什么 | 评分方式 |
|---|---|---|---|---|
| Proposal | **Tue 10/20 11:59 pm** | 4% | 一份 PDF（NeurIPS'22 模板，约 2 页，不含 references，不要 abstract），写明组员 | 一人提交、加组员（Ed #141） |
| Milestone | Tue 11/10 11:59 pm | 2% | 代码 + 报告草稿，展示"做了实质工作" | credit / no credit |
| Final | Thu 12/10 11:59 pm | 24% | Medium 博客**草稿链接**（不要自己发布）+ Medium 账号名 + Colab 链接 | 见下方 rubric；**final 不能用 late period** |

Final 的 80 分（来自 `Project-Grading-Rubric.docx`，Project 1）：
- 博客 50 分：Motivation & data/task 10 分，模型的合适程度和讲解 10 分，Insights + results 10 分，Figures 10 分，PyG code snippets 10 分
- Colab 25 分：代码正确性和设计 15 分，文档（类/函数说明、注释）10 分
- Medium 账号名 5 分（交了就有）

Rubric 里 Insights 拿满分（10/10）的条件是"多项做得好的分析"，示例有：多组 ablation、多个模型架构对比、explainability 分析、在数据不同子集上的表现。本计划覆盖其中三项。

## 2. 已有的东西（截至 10/20）

- 数据：`3-Teamwork/data-GraphLand/` 里有 `tolokers-2.zip`、`artnet-exp.zip`、`city-roads-M.zip`（来自 Zenodo record 16895532）。Colab 里直接用 `torch_geometric.datasets.GraphLandDataset` 下载即可，不需要这些 zip。
- 可行性实验（CPU，单种子，小模型）：`3-Teamwork/Feasibility-Results-by-Claude.md`。主要结论：residual + BN 在 6 个（模型，数据集）组合里有 5 个最好；GraphSAGE 在 tolokers-2 上对技巧不敏感；加了 residual 的 GNN 都超过 MLP 和梯度提升树。
- Colab 初稿：`3-Teamwork/GraphLand-ClassicGNN-feasibility-by-Claude.ipynb`（数据加载、模型、ablation 循环、GBDT baseline 都已写好）。

## 3. 完整实验计划

### 3.1 数据

| 数据集 | 领域 | 节点 / 无向边 | 特征 | 任务 | 指标 |
|---|---|---|---|---|---|
| `tolokers-2` | 众包平台（Toloka）的工人（边的具体定义写进博客前请对照 GraphLand 论文核对） | 11,758 / 519,000 | 19 | 二分类：是否被封号（`was_banned`，正例 21.8%） | AP（官方），附 ROC-AUC |
| `artnet-exp` | 艺术创作者社交网络 | 50,405 / 280,348 | 75 | 二分类：`explicit_content`（正例 10%） | AP，附 ROC-AUC |
| 可选：`city-roads-M` | 城市路网 | 57,073 / 107,104 | 68 | 回归：路段车速 | R²（检查结论能否推广到回归任务） |

划分方式：
- 主实验用 `RH`（随机 50/25/25，transductive）。
- 扩展实验用 `TH`（按时间划分 50/25/25），GraphLand 论文发现这种划分下所有模型都会变差，正好检验技巧在分布漂移下是否还有用。`city-roads-M` 没有 `TH`。

### 3.2 模型

统一结构：`Linear(in→h) → [Conv → Norm → ReLU → Dropout → (+ residual)] × L → Linear(h→2)`

| 类别 | 模型 | 来源 / 对应课程 |
|---|---|---|
| 经典 GNN | GCN [Kipf & Welling 2017]，GraphSAGE [Hamilton et al. 2017]，GAT [Veličković et al. 2018] | L3、L4 |
| 不用图的对照组 | MLP（同样的技巧），梯度提升树（原始特征） | — |
| 强对照组 | LightGBM-NFA：梯度提升树 + 邻居聚合特征（邻居特征的 mean/max/min），GraphLand 论文里最强的 baseline | — |
| Graph Transformer | GPS [Rampášek et al. 2022]，用 PyG 的 `GPSConv`；可选 SGFormer [Wu et al. 2023] | L8 |

### 3.3 Ablation 和分析（对应 rubric 的 Insights）

| # | 分析 | 具体设置 | 想回答的问题 | 对应课程 |
|---|---|---|---|---|
| A1 | 技巧 ablation | {residual 开/关} × {norm: none / BN / LN} × dropout ∈ {0, 0.2, 0.5}，3 个 GNN | 哪个技巧贡献最大？对哪个模型最有用？ | L4–L5（design space、训练技巧） |
| A2 | 深度 | L ∈ {2, 4, 8}，residual 开/关 | 没有 residual 时深层 GNN 会不会 over-smoothing？residual 能不能救回来？ | L5 |
| A3 | 模型对比 | 最好设置的 GCN/SAGE/GAT vs GPS vs MLP vs LightGBM-NFA | "经典 GNN 是强 baseline"在工业图上成立吗？ | L3、L4、L8 |
| A4 | 按节点度数分组 | 测试节点按度数分 4 组，分别计算 AP | 技巧的提升集中在低度数还是高度数节点？ | L2–L3 |
| A5 | 时间划分 | `TH` 上重复 A3 | 分布漂移下技巧和结论是否还成立？ | — |
| A6（可选） | 可解释性 | 用 PyG 的 `GNNExplainer` 解释几个被判为欺诈的 tolokers 节点 | 模型在看哪些邻居、哪些特征？ | L5 |

统计规范：每个设置跑 **5 个种子**，报告 mean ± std；超参数按 val AP 选，test 只在最后读一次。

超参数搜索范围（每个模型）：hidden ∈ {64, 128, 256}，lr ∈ {1e-3, 5e-3}，L 按 A2，dropout 按 A1；epoch 最多 1000，patience 100。

### 3.4 算力估计

- 可行性实验在 4 核 CPU 上，hidden 64 / 3 层，每组 6–16 分钟。
- Colab T4 GPU 上同样规模预计每组不到 1 分钟。A1（3 模型 × 18 种组合 × 5 种子 × 2 数据集 ≈ 540 组）在 Colab 上约需 3–6 小时，**建议分给不同组员并行跑**，或者先用 1 个种子筛选，只对关键设置跑 5 个种子。
- 课程提供 Google Cloud 额度（项目说明 §4.5），需要时再申请；GPU 配额审批要几天，想用的话尽早申请。

## 4. Milestone（11/10）交付清单

Milestone 只看是否做了实质工作（credit / no credit）。建议交：

- [ ] 一个能跑通的 Colab：数据加载、训练/评估 pipeline、A1 的完整结果（5 个种子）
- [ ] LightGBM-NFA baseline 跑出结果
- [ ] 报告草稿（可以直接写成博客草稿的前半部分）：问题与动机、数据描述、模型设计和指标、A1 的结果表
- [ ] 一段话写剩下的计划（A2–A5）

## 5. 最终博客大纲（英文，约 10 分钟阅读）

开头必须写：*"By XXX, YYY, ZZZ as part of the Stanford CS224W course project."*（项目说明 §6）

| 节 | 内容 | 对应 rubric | 图 / 代码 |
|---|---|---|---|
| 1. Hook | 一个具体场景：众包平台怎样从工人的合作关系里找出作弊者 | Motivation 10 | 封面图：tolokers 子图，欺诈节点标红 |
| 2. Why graphs? | 为什么"和谁一起工作"能帮助判断欺诈；homophily 的直观解释 | Motivation | 欺诈节点和正常节点的邻居标签分布对比图 |
| 3. Data | GraphLand 介绍、两个数据集的统计、任务和指标（为什么用 AP 不用 accuracy） | Motivation | 数据统计表；度数分布图 |
| 4. Classic GNNs in 5 minutes | 以消息传递为主线讲 GCN / SAGE / GAT 的区别（写公式）；面向不熟悉 graph ML 的读者 | Model 10 | 消息传递示意图（自己画）；snippet 1：`GCNConv/SAGEConv/GATConv` 的切换 |
| 5. The three tricks | residual、norm、dropout 各自解决什么问题（over-smoothing、训练稳定性、过拟合） | Model | 网络结构图；snippet 2：带技巧的 `forward()` |
| 6. Experimental setup | 划分、种子、超参数选择、baseline（MLP、LightGBM-NFA、GPS） | Model | snippet 3：训练/评估循环；snippet 4：用 PyG 构造邻居聚合特征 |
| 7. Results | A1 ablation、A3 模型对比 | Insights 10 | ablation 热力图（模型 × 技巧）；带误差条的柱状图 |
| 8. Deeper look | A2 深度曲线、A4 度数分组、A5 时间划分、（可选）A6 解释 | Insights | 深度 vs AP 折线图；度数分组柱状图；GNNExplainer 子图 |
| 9. Takeaways | 3 条结论 + 对实践者的建议 | Insights | 一张总结表 |
| 10. References & Colab link | [1] [2] 编号引用；Colab 链接 | — | — |

Figures（10 分）的要求：图要清楚、有说明文字、类型多样（示意图、结果图、代码输出截图）。上表规划了 8–10 张，全部自己画。
Code snippets（10 分）的要求：多段、精选、有解释。上表规划了 4 段。

注意：
- 博客由一个组员建 Medium 草稿，其他人先在 Google Doc 里一起写，最后再粘贴过去（§4.3）。
- **不要自己发布**，交的是 "Share draft link"。
- 不要批评别的研究或机构（§6）。

## 6. Colab 结构（25 分）

§4.4 要求：开头有总结，有复现博客所有结果的全部代码，每个 cell 有详细注释。

1. 标题 + 一段总结（任务、数据、结论）+ 博客链接
2. 安装与导入
3. 数据：加载、统计、可视化（每个函数写 docstring）
4. 模型：`ClassicGNN` 类（docstring 写清每个参数）
5. 训练 / 评估工具函数
6. 实验 A1–A5：每个实验一节，开头一段 markdown 说明目的
7. 结果汇总表和画图代码（博客里的图都从这里生成）
8. 结论

代码规范：固定随机种子；所有超参数集中写在一个 config 字典里；结果存 CSV，方便画图和复查。

## 7. 分工建议（3 人）

| 角色 | 负责 | Milestone 前 | Final 前 |
|---|---|---|---|
| A：数据 + baseline | 数据加载、统计、LightGBM-NFA、MLP、度数分组分析（A4） | 数据部分和 baseline 跑完 | A4、数据相关的图 |
| B：GNN 实验 | 模型代码、A1 ablation、A2 深度、A5 时间划分 | A1 跑完 | A2、A5、GPS |
| C：博客 + 可视化 | 博客结构、示意图、结果图、Medium 草稿 | 博客前半部分草稿 | 全文、所有图、A6（可选） |

三个人都要能讲清全部内容，因为 mentor 会给整个组打分。

## 8. 时间线

| 时间 | 事项 |
|---|---|
| 10/20 | 交 proposal |
| 10/21–10/27 | 等 mentor 分配（proposal 截止后才分配，Ed #99）；把 Colab 初稿整理成团队版本；跑 A1 单种子筛选 |
| 10/28–11/09 | A1 五种子完整版 + LightGBM-NFA；写 milestone 报告 |
| **11/10** | 交 milestone |
| 11/11–11/24 | A2、A3（含 GPS）、A4、A5；和 mentor 见一次面（推荐，不强制，§4.2） |
| 11/25–12/06 | 写博客、画图、整理 Colab 注释 |
| 12/07–12/09 | 互相审阅，检查 Colab 能从头跑通 |
| **12/10** | 交 final（不能用 late period） |

期中考试大约在 11 月中旬（以 Timeline-by-Claude.md 为准），11/11–11/24 这段要留出复习时间。

## 9. 风险和对策

| 风险 | 对策 |
|---|---|
| 结论太"显然"，Insights 拿不到满分 | 重点放在反例和细节上：SAGE 为什么对技巧不敏感、BN 单独用为什么会伤害 GAT、时间划分下结论会不会变 |
| GPS 在 5 万节点上显存不够 | 用 `GPSConv` 的 Performer 注意力，或者只在 tolokers-2 上跑 |
| Colab 断线 / 跑太久 | 每组实验结果立刻写进 Google Drive 的 CSV；先单种子筛选 |
| 和往届项目重复 | 往届没有基于 GraphLand 的项目（见 Past-Projects-by-Claude.md），而且 GraphLand 是 2025 年的新 benchmark |
| 数据集许可 | GraphLand 在 Zenodo 公开，满足"数据必须公开"的硬性要求 |

## 10. 关键引用

1. Luo, Shi, Wu. *Classic GNNs are Strong Baselines: Reassessing GNNs for Node Classification.* NeurIPS 2024. arXiv:2406.08993
2. Bazhenov et al. *GraphLand: Evaluating Graph Machine Learning Models on Diverse Industrial Data.* NeurIPS 2025 Datasets & Benchmarks. arXiv:2409.14500
3. Kipf & Welling. *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR 2017
4. Hamilton, Ying, Leskovec. *Inductive Representation Learning on Large Graphs.* NeurIPS 2017
5. Veličković et al. *Graph Attention Networks.* ICLR 2018
6. Rampášek et al. *Recipe for a General, Powerful, Scalable Graph Transformer (GPS).* NeurIPS 2022
7. Ioffe & Szegedy. *Batch Normalization.* ICML 2015；He et al. *Deep Residual Learning.* CVPR 2016
8. Fey & Lenssen. *Fast Graph Representation Learning with PyTorch Geometric.* 2019
