# 工业图上的经典 GNN：到底什么真正有用？

> 中文对照版（Written by Claude），对应英文 blog-refined.md，仅供组内阅读。

*我们把同时能看到邻居特征的树模型和经典 GNN 做比较，然后在两个 GraphLand 数据集上测试残差连接、归一化以及我们自己提出的 stacking 方法。*

*Hongrui Wu, Haoyue Xiao, and Shatong Zhu · Stanford CS224W · Autumn 2026*

![经典 GNN 与提升树：工业场景中的用户既有表格特征也有连边，我们测试如何最好地利用二者。](assets/fig_cover.png)

**Colab notebook：** [在 Colab 中打开](https://colab.research.google.com/drive/15pYJBmefefnFs0Pyu6c6GgnG5hwr3XJ2)

**TL;DR**

- 加上残差连接、BatchNorm 和 dropout 的 GCN 和 GAT 在两个数据集上都超过了 LightGBM，即使 LightGBM 也能看到邻居特征。
- 简单的邻居特征已经能解释大部分提升：在 `tolokers-2` 上，它们把 LightGBM 的 AP 从 0.481 提高到 0.615。
- 残差连接让 GCN 可以加深层数而不损失准确率。
- **我们的补充：stacking**（把树模型的预测作为 GNN 的一个额外输入），在 `artnet-exp` 上对三种 GNN 都有帮助，但在 `tolokers-2` 上效果不明显。

众包平台上的一个工人有一行特征。这个工人还和做过相同任务的其他工人相连。如果我们想找出因作弊被封禁的工人，模型应该用特征表、图，还是两者都用？

这个问题是我们项目的出发点。[Luo et al. (2024)](https://arxiv.org/abs/2406.08993) 发现，只要精心设置残差连接、归一化和 dropout，经典图神经网络（GCN、GraphSAGE 和 GAT）在许多节点分类基准上可以追平甚至超过近期的图 Transformer。这些基准大多是学术图。我们想在工业数据上检验同样的配方，因为在工业数据上，梯度提升树是很强的替代方案。

我们使用 [GraphLand](https://arxiv.org/abs/2409.14500) 中的两个数据集。GCN 和 GAT 既超过了普通的 LightGBM，也超过了额外接收邻居特征的 LightGBM。但细节很重要：残差连接帮助 GCN 用上更多层，而把树模型的预测输入 GNN 在两个数据集中的一个上带来了明显提升。

> 所以真正有用的问题是：每个模型缺少什么信息，哪些设计选择能帮它利用这些信息？

## 两张图，两个预测任务

**`tolokers-2`** 包含 Toloka 众包平台上的工人。如果两个工人做过同一个任务，他们之间就有一条边；标签表示该工人是否因作弊被封禁。它有 **11,758 个节点、19 个输入特征，正样本占 21.8%**。

**`artnet-exp`** 包含一个艺术社交网络的用户以及他们之间的连接。标签表示用户是否发布露骨内容。它有 **50,405 个节点、75 个输入特征，正样本占 10.0%**。很多用户的邻居非常少。

![每张图的一个小样本。tolokers-2 很稠密；在 artnet-exp 中很多用户只有一条边。](assets/fig_subgraphs.png)

*图 1. 在每张图的四个测试节点周围采样的约 80 个节点（蓝色 = 正样本）。`tolokers-2` 很稠密；在 `artnet-exp` 中很多用户只有一条边。*

两张 PyG 图分别存储了 519,000 和 280,348 条边记录。两者都能放进内存，所以我们用全批量（full-batch）训练。GraphLand 还提供了预处理和固定的训练/验证/测试掩码：

```python
from torch_geometric.datasets import GraphLandDataset

data = GraphLandDataset(root='data', name='tolokers-2', split='RH')[0]
data.x = torch.nan_to_num(data.x.float())   # missing values -> 0
data.y = data.y.view(-1).long()
# data.edge_index, data.train_mask, data.val_mask, data.test_mask are ready to use
```

**为什么用 AP 而不是准确率？**

类别不平衡。在 `artnet-exp` 上，对所有用户都预测"负类"就已经有 90% 的准确率，但找不到任何正类用户。所以我们使用 **平均精度（average precision，AP）**，这是 GraphLand 在这些数据集上的官方指标。AP 越高，说明精确率与召回率的权衡越好；随机猜测得到的 AP 等于正样本比例。

**两种划分**

我们的主要设置是随机划分 **RH**，约 50/25/25% 的节点分别用于训练、验证和测试。之后我们在 **TH** 上复用相同的配置，TH 是时间划分：模型在较早的节点上训练，在较新的节点上测试。两者都是只隐藏标签的全图实验，所以 TH 并不能完整模拟未来的真实部署，因为部署时未来的连边也是缺失的。

## 一个共享模型让比较更公平

每个经典 GNN 都由一个线性编码器、三个消息传递模块和一个线性分类器组成。一个模块把图卷积与归一化、ReLU、dropout 和残差连接组合在一起。

![经典 GNN 模块用图卷积、归一化、ReLU 和 dropout 变换当前节点状态，然后通过残差路径加回原始状态。](assets/fig_model_block.png)

*图 2. GCN、GraphSAGE 和 GAT 共享的模块。在消融实验中可以关掉残差连接和归一化。*

图卷积决定节点如何利用它的邻居：

- **GCN**（[Kipf and Welling, 2017](https://arxiv.org/abs/1609.02907)）：对节点自身及其邻居的特征按度加权求平均。
- **GraphSAGE**（[Hamilton et al., 2017](https://arxiv.org/abs/1706.02216)）：对邻居特征求平均，并单独变换节点自身的特征。
- **GAT**（[Veličković et al., 2018](https://arxiv.org/abs/1710.10903)）：为每个邻居学习一个注意力权重；我们使用四个注意力头。

在 PyG 中，整个模型很短：

```python
class ClassicGNN(nn.Module):
    def __init__(self, in_dim, hidden=64, layers=3, dropout=0.5):
        super().__init__()
        self.encoder = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList(GCNConv(hidden, hidden) for _ in range(layers))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(layers))
        self.head, self.dropout = nn.Linear(hidden, 2), dropout

    def forward(self, x, edge_index):
        h = self.encoder(x)
        for conv, norm in zip(self.convs, self.norms):
            z = F.relu(norm(conv(h, edge_index)))
            h = h + F.dropout(z, self.dropout, self.training)   # residual
        return self.head(h)
```

把 `GCNConv` 换成 `SAGEConv` 或 `GATConv(hidden, hidden // 4, heads=4)`，就得到另外两个模型。配方的三个部分各有一个作用：

- **残差连接**：为当前表示保留一条直接通路，让每个模块在其基础上做加法，而不是替换它。
- **BatchNorm**：对隐藏层激活做归一化。
- **Dropout**：训练时随机丢弃部分激活。我们把 dropout 作为配方的一部分来调参，但没有单独做 dropout 消融实验。

**我们和什么比较？**

- **MLP**：结构相同，只是用线性层代替图卷积，所以它从不看图。
- **LightGBM**（[Ke et al., 2017](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)）：在原始节点特征上训练的梯度提升树。
- **LightGBM-NFA**：更难的基线。它还会接收每个节点邻居特征的均值、最大值和最小值，用来检验简单的邻居汇总是否已经捕获了有用的图信息。

**公平调参**

GCN、GraphSAGE、GAT 和 MLP 使用相同的八组配置网格：隐藏维度 {64, 128}、学习率 {0.001, 0.005}、dropout {0.2, 0.5}。我们在 seed 0 上选出验证集 AP 最好的配置，然后用五个随机种子运行。

训练使用全批量 Adam，最多 300 个 epoch。我们记录验证集 AP 最好的那个 epoch 的测试 AP，并在连续 50 个 epoch 没有提升后停止：

```python
best_val, bad_epochs = -1.0, 0
for epoch in range(300):
    model.train(); optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    F.cross_entropy(out[data.train_mask], data.y[data.train_mask]).backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        prob = model(data.x, data.edge_index).softmax(-1)[:, 1].cpu().numpy()
    val_ap = average_precision_score(y[val], prob[val])
    if val_ap > best_val:                 # new best epoch: remember its test score
        best_val, test_ap, bad_epochs = val_ap, average_precision_score(y[test], prob[test]), 0
    elif (bad_epochs := bad_epochs + 1) >= 50:
        break                             # early stopping
```

[Colab notebook](https://colab.research.google.com/drive/15pYJBmefefnFs0Pyu6c6GgnG5hwr3XJ2) 中有完整设置；本文的代码片段展示主要步骤，并沿用 notebook 中的 import 和变量。

## 邻居汇总是一个很强的基线

第一组比较回答两个问题：图信息有没有帮助？学习如何聚合邻居信息，是否比固定的汇总更有帮助？

> **简短回答：** 两个都是肯定的，但在 `tolokers-2` 上，大部分提升已经来自固定汇总。

![各数据集上所有模型的随机划分测试 AP。GCN 和 GAT 在两个数据集上都超过 LightGBM-NFA；GraphSAGE 只在 artnet-exp 上超过。Stacking 的点是橙色的。](assets/fig_main_comparison.png)

*图 3. 随机划分测试 AP，五个随机种子的均值 ± 标准差（GPS：三个）。灰色：不用图；深灰色：LightGBM-NFA；蓝色：经典 GNN；浅蓝色：GPS；橙色：stacking（我们的方法）。每个数据集使用各自的刻度。*

在 `tolokers-2` 上，普通 LightGBM 达到 **0.481 AP**。加入邻居汇总后提高到 **0.615**。这一跳比下一步（换成 GCN，达到 **0.642**）更大。大部分有用信号已经可以通过基于图构造的简单特征拿到。

GCN 和 GAT 在两个数据集上都超过了 LightGBM-NFA。GraphSAGE 并非总是如此：它在 `tolokers-2` 上的 **0.602** 低于 NFA 的 **0.615**。在 `artnet-exp` 上，三种经典 GNN 都超过了 NFA 的 **0.479**，GAT 达到 **0.507**。

这说明基线的选择很重要。如果只和使用原始特征的模型比较，GNN 的优势会显得大得多。

**这些数字可信吗？**

我们把结果与 GraphLand 论文（[Bazhenov et al., 2025](https://arxiv.org/abs/2409.14500)，Table 3a）报告的结果做了对比，该论文使用相同的随机划分。

![每个数据集上五个模型的我方测试 AP 与 GraphLand 报告的 AP 并排对比；所有配对的差距都在约 0.04 以内。](assets/fig_sanity.png)

*图 4. 我们的测试 AP（实心）与 GraphLand 报告的 AP（空心）对比，随机划分 RH。*

所有差异都在约 0.04 AP 以内，而且 GraphLand 在 `tolokers-2` 上同样是 GraphSAGE 低于 LightGBM-NFA。所以我们的流程复现了该基准，GraphSAGE 这个例外也不是我们的设置造成的。

## 配方中的哪些部分有帮助？

接下来我们测试归一化，以及深度与残差连接之间的相互作用。这样可以把模型名称和围绕它的设计选择区分开。

### BatchNorm 赢下了每一组比较，但优势很小

> **简短回答：** 用 BatchNorm；LayerNorm 不是一个稳妥的替代品。

![在全部六个数据集与模型组合中，BatchNorm 的平均测试 AP 都最高；图中还展示了不做归一化和 LayerNorm 的结果。](assets/fig_norm.png)

*图 5. 归一化消融，保留残差连接。标记表示均值；误差线表示五个随机种子的标准差。*

在全部六个数据集与模型组合中，BatchNorm 的平均 AP 都最高。它相对于不做归一化的优势在约 **0.004 到 0.022 AP** 之间。LayerNorm 在六组中有五组持平或低于不做归一化。

所以这里我们默认使用 BatchNorm。但优势很小，部分误差线有重叠，而且五个随机种子不足以说明这些差异在统计上显著。

### 残差连接改变了 GCN 加深后的表现

> **简短回答：** 有残差连接时，更深的 GCN 保持不变或变得更好；没有残差连接时，它们会变差。

![有无残差连接时 GCN 在 2、4、8 层的测试 AP。带残差的 GCN 在 tolokers-2 上有所提升，并避免了 artnet-exp 上无残差时的大幅下降。](assets/fig_depth.png)

*图 6. 使用 BatchNorm 的 GCN 深度消融。三个随机种子的均值和标准差。notebook 中也报告了 GraphSAGE 的结果。*

没有残差连接时，GCN 在 `artnet-exp` 上从 **两层的 0.469 降到八层的 0.424**。有残差连接时，它从 **0.486 升到 0.496**。在 `tolokers-2` 上，随着深度增加，带残差的版本从 **0.638 提高到 0.652**，甚至比我们调好的三层模型还要好。

所以在这些实验中，残差连接让更深的 GCN 变得有用。仅凭 AP 并不能说明它们防止了过平滑（over-smoothing，即节点状态变得过于相似）；更容易优化也可能起了作用。GraphSAGE 在这组扫描中不太敏感。一个可能的原因是它对节点自身特征做单独变换，但我们没有直接验证这一点。

## 我们的补充：树模型能否给 GNN 补上它缺少的东西？

强大的树基线让我们想到一个简单的想法：让 GNN 在原始特征旁边看到树模型的预测。我们称之为 **stacking**：在每个节点的输入向量中加入一个 LightGBM 概率。

![Stacking 为每个节点生成一个树模型概率：训练节点使用 out-of-fold 预测，验证和测试节点使用在全部训练节点上拟合的树。该概率在进入 GNN 之前与原始特征拼接。](assets/fig_stacking.png)

*图 7. Stacking，我们的补充：一个额外特征，对训练节点和留出节点用不同方式生成。图的边照常进入 GNN。*

**一个陷阱**

关键细节在于如何为训练节点生成预测。如果树模型在拟合时用到了节点自己的标签，就会给 GNN 一个过于容易的输入，GNN 会学着过度信任它。所以我们使用 **五折 out-of-fold 预测**：每个训练节点由在其余四折上拟合的树打分。验证和测试节点由在全部训练节点上拟合的树打分。

```python
train = np.flatnonzero(data.train_mask.numpy())
rest = np.flatnonzero(~data.train_mask.numpy())
p = np.zeros(len(y), dtype=np.float32)
cv = StratifiedKFold(5, shuffle=True, random_state=seed)
for fit, held_out in cv.split(train, y[train]):
    tree = lgb.LGBMClassifier(**params)
    tree.fit(X[train[fit]], y[train[fit]])
    p[train[held_out]] = tree.predict_proba(X[train[held_out]])[:, 1]
tree = lgb.LGBMClassifier(**params).fit(X[train], y[train])
p[rest] = tree.predict_proba(X[rest])[:, 1]
x_aug = torch.cat([data.x, torch.from_numpy(p[:, None])], dim=1)
```

> **简短回答：** stacking 在 `artnet-exp` 上对每种 GNN 都有帮助，但在 `tolokers-2` 上效果不明显。

在 `artnet-exp` 上，stacking 让 GCN 提高 **0.020 AP**，GraphSAGE 提高 **0.017**，GAT 提高 **0.012**（图 3 中的橙色点）。GAT 加 stacking 达到 **0.519**，是我们在这个数据集上最好的平均结果。

在 `tolokers-2` 上，变化分别为 **−0.006、+0.006 和 +0.010 AP**（由未四舍五入的均值计算）。它们和不同随机种子之间的波动差不多大，所以我们在这里看不到明确的收益。

**为什么只在一个数据集上有效？**

`artnet-exp` 有 75 个特征，而且很多用户的邻居很少，所以树模型能找到小型 GNN 没有充分利用的表格信号。`tolokers-2` 只有 19 个特征，而且普通 LightGBM 在那里远远落后于 GNN，所以它的预测几乎没有带来新信息。下面的度分析与这个看法一致。

### 节点度有助于解释这种差异

整体分数可能掩盖了到底是哪些用户受益。我们按度把测试节点分成四个大小相等的组，并在每组内比较模型。

![在 artnet-exp 上，GAT 在度最低的组中落后于使用原始特征的 LightGBM，而 GAT 加 stacking 改善了这一组。在度最高的组中，GAT 相对于树模型的优势更大。](assets/fig_degree.png)

*图 8. `artnet-exp` 按度四分位数分组的测试 AP，seed 0。相同度的节点可能落入相邻的组。请在组内比较模型；不同组之间的 AP 还取决于各组的正样本比例。*

在度最低的组中（每个节点只有一个邻居），GAT 达到 **0.350**，低于使用原始特征的 LightGBM 的 **0.369**。Stacking 把 GAT 提高到 **0.381**。在度最高的组中，GAT 已经达到 **0.662**，相比之下 LightGBM 为 **0.509**，LightGBM-NFA 为 **0.596**。

这与"树特征在邻居信息有限的地方帮助 GNN"的想法一致。但它不能证明 stacking 为什么有效：度、特征质量和正样本比例可能同时变化，而且这个分析只用了一个随机种子。在 `tolokers-2` 上，GCN 和 GAT 在每个四分位组中都已经超过两种 LightGBM 模型，所以同样的解释不一定适用。

## 图 Transformer 更好吗？

> **简短回答：** 在我们的设置中不是，但我们的比较有局限。

我们还基于 [Rampášek et al. (2022)](https://arxiv.org/abs/2205.12454)，用 PyG 的 `GPSConv` 测试了一个 GPS 模型。每一层把局部 GCN 消息传递和覆盖所有节点的全局 Performer 注意力结合起来：

```python
from torch_geometric.nn import GCNConv, GPSConv

layer = GPSConv(
    channels=64,
    conv=GCNConv(64, 64),      # local message passing
    heads=4,
    dropout=0.2,
    attn_type='performer',     # linear-time global attention, fits 50k nodes
)
h = layer(h, edge_index)       # residuals and normalization are inside
```

我们的三层模型在 `tolokers-2` 上达到 **0.599**，在 `artnet-exp` 上达到 **0.461**，低于 GCN、GAT 和 LightGBM-NFA（图 3 中的浅蓝色点）。但它只用了一组配置和三个随机种子，没有相同的调参预算，也没有位置编码或结构编码。这个结果只描述我们的设置，并不能说明调好的图 Transformer 更差。

## 时间划分改变了结论

> **简短回答：** 每个模型在较新的节点上都会变差；在 `artnet-exp` 上 GNN 仍然超过树模型，但它们之间的排序发生了变化。

我们在时间划分上复用随机划分的配置，不重新调参。这能显示当测试节点更新时，结果还有多少能保留下来。

![在 artnet-exp 上，图中每个模型的时间划分 AP 都低于随机划分 AP。GCN 加 stacking 的时间划分均值最高。](assets/fig_split_rh_th.png)

*图 9. `artnet-exp`：随机划分与时间划分对比，五个随机种子的均值 ± 标准差。两种划分使用相同的模型配置。*

在 `artnet-exp` 上，每个模型都损失约 **0.07 到 0.10 AP**。经典 GNN 仍然超过树基线，但它们之间的排序发生了变化：在 RH 上 GraphSAGE 略高于 GCN，在 TH 上则略低。在我们于 TH 上运行的模型中，**GCN 加 stacking 最好，达到 0.419 AP**。我们在 TH 上只运行了 GCN 版本的 stacking。

`tolokers-2` 更难解读。它的正样本比例从 **训练集的 35.6% 变为验证集的 8.0% 和测试集的 8.6%**，测试 AP 的标准差达到 **0.113**。我们不会把那个排序当作稳定结果。另外，AP 取决于正样本比例，所以从 RH 到 TH 的下降并不能单纯衡量模型变差了多少。

## 我们会带到下一个项目中的经验

对于这两个数据集，带残差连接、BatchNorm 和 dropout 的经典 GNN 是一个很强的选择。我们的结果还提示了一个工作顺序：

1. **先建立一个感知图结构的树基线。** 邻居汇总能捕获大量信号，尤其是在 `tolokers-2` 上。
2. **再用清晰的验证流程比较一个规模适中的 GCN 或 GAT。** 尝试更深的模型时残差连接很重要；在我们的设置中 BatchNorm 是最好的归一化方式。
3. **尝试 out-of-fold 树特征，并检查谁从中受益。** `artnet-exp` 上的提升值得关注，但 `tolokers-2` 上好坏参半的结果说明 stacking 并不是自动的改进。

**局限性**

- 只有两个中等规模的二分类任务。
- 调参网格较小，且都是全批量模型。
- 没有单独的 dropout 消融，也没有直接检验 stacking 为什么有效；GPS 没有得到相同的调参预算。
- `tolokers-2` 的时间划分结果不稳定（见上文）。

## 代码与可复现性

[Colab notebook](https://colab.research.google.com/drive/15pYJBmefefnFs0Pyu6c6GgnG5hwr3XJ2) 包含所有实验和完整的结果表。本文使用我们保存的 **362 次运行** 日志，其中包括调参网格。主比较、stacking、归一化和时间划分实验使用五个随机种子；深度和 GPS 使用三个；度分析使用 seed 0。

notebook 默认以 `QUICK = True` 模式运行（1 个随机种子，30 个 epoch），这只用来检查代码能否跑通；那些数字不是本文报告的结果。设置 `QUICK = False` 可运行完整设置，或者上传 `results.jsonl` 和 `degree_quartiles.csv` 来重建第 8 节中报告的数字。

## References

- J. L. Ba, J. R. Kiros, G. E. Hinton. [Layer Normalization](https://arxiv.org/abs/1607.06450). 2016.
- G. Bazhenov, O. Platonov, L. Prokhorenkova. [GraphLand: Evaluating Graph Machine Learning Models on Diverse Industrial Data](https://arxiv.org/abs/2409.14500). NeurIPS Datasets and Benchmarks, 2025.
- W. L. Hamilton, R. Ying, J. Leskovec. [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216). NeurIPS, 2017.
- K. He, X. Zhang, S. Ren, J. Sun. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR, 2016.
- S. Ioffe, C. Szegedy. [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167). ICML, 2015.
- G. Ke et al. [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). NeurIPS, 2017.
- T. N. Kipf, M. Welling. [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907). ICLR, 2017.
- Y. Luo, L. Shi, X.-M. Wu. [Classic GNNs are Strong Baselines: Reassessing GNNs for Node Classification](https://arxiv.org/abs/2406.08993). NeurIPS, 2024.
- L. Rampášek et al. [Recipe for a General, Powerful, Scalable Graph Transformer](https://arxiv.org/abs/2205.12454). NeurIPS, 2022.
- P. Veličković et al. [Graph Attention Networks](https://arxiv.org/abs/1710.10903). ICLR, 2018.
