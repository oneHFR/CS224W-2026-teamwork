# Classic GNNs on Industrial Graphs: What Really Helps?

*We compare tree models that also see neighbor features with classic GNNs, then test residual connections, normalization and our own stacking idea on two GraphLand datasets.*

*Hongrui Wu, Haoyue Xiao, and Shatong Zhu · Stanford CS224W · Autumn 2026*

![Classic GNNs versus boosted trees: industrial users have both tabular features and links, and we test how best to use them.](assets/fig_cover.png)

**Colab notebook:** [open in Colab](https://colab.research.google.com/drive/15pYJBmefefnFs0Pyu6c6GgnG5hwr3XJ2)

**TL;DR**

- GCN and GAT with residual connections, BatchNorm and dropout beat LightGBM on both datasets, even when LightGBM also sees neighbor features.
- Simple neighbor features already explain much of the gain: on `tolokers-2` they lift LightGBM from 0.481 to 0.615 AP.
- Residual connections let GCN go deeper without losing accuracy.
- **Our addition, stacking** (a tree prediction as one extra GNN input), helps all three GNNs on `artnet-exp`, but not clearly on `tolokers-2`.

A worker on a crowdsourcing platform has a row of features. The same worker is also linked to other workers who did the same tasks. If we want to find workers who were banned for cheating, should the model use the feature table, the graph, or both?

This question is the starting point of our project. [Luo et al. (2024)](https://arxiv.org/abs/2406.08993) found that classic graph neural networks (GCN, GraphSAGE and GAT) can match or beat recent graph transformers on many node classification benchmarks, if they are set up with care: residual connections, normalization and dropout. Most of those benchmarks are academic graphs. We wanted to test the same recipe on industrial data, where gradient-boosted trees are a strong alternative.

We use two datasets from [GraphLand](https://arxiv.org/abs/2409.14500). GCN and GAT beat both plain LightGBM and a LightGBM that also receives neighbor features. But the details matter: residual connections help GCN use more layers, and feeding tree predictions into a GNN gives a clear gain on one of the two datasets.

> So the useful question is: what information is each model missing, and which design choices help it use that information?

## Two graphs, two prediction tasks

**`tolokers-2`** contains workers on the Toloka crowdsourcing platform. Two workers are linked if they did the same task, and the label says whether a worker was banned for cheating. It has **11,758 nodes, 19 input features and 21.8% positive labels**.

**`artnet-exp`** contains users of an art social network and the links between them. The label says whether a user posts explicit content. It has **50,405 nodes, 75 input features and 10.0% positive labels**. Many users have very few neighbors.

![A small sample of each graph. tolokers-2 is dense; in artnet-exp many users have only one link.](assets/fig_subgraphs.png)

*Figure 1. About 80 nodes sampled around four test nodes of each graph (blue = positive). `tolokers-2` is dense; in `artnet-exp` many users have a single link.*

The PyG graphs store 519,000 and 280,348 edge entries. Both fit in memory, so we train full-batch. GraphLand also provides the preprocessing and fixed train/validation/test masks:

```python
from torch_geometric.datasets import GraphLandDataset

data = GraphLandDataset(root='data', name='tolokers-2', split='RH')[0]
data.x = torch.nan_to_num(data.x.float())   # missing values -> 0
data.y = data.y.view(-1).long()
# data.edge_index, data.train_mask, data.val_mask, data.test_mask are ready to use
```

**Why AP, not accuracy?**

The classes are imbalanced. On `artnet-exp`, predicting "negative" for every user already gives 90% accuracy, but finds no positive user. So we use **average precision (AP)**, GraphLand's official metric for these datasets. Higher AP means a better precision-recall trade-off, and a random guess gets an AP equal to the positive rate.

**Two splits**

Our main setting is the random split **RH**, with about 50/25/25% of nodes for training, validation and testing. Later we reuse the same configurations on **TH**, a temporal split: the model trains on older nodes and is tested on newer ones. Both are full-graph experiments where only the labels are hidden, so TH is not a full simulation of a future deployment, where future links would also be missing.

## One shared model makes the comparison fair

Each classic GNN uses a linear encoder, three message-passing blocks and a linear classifier. One block combines a graph convolution with normalization, ReLU, dropout and a residual connection.

![A classic GNN block transforms the current node states with graph convolution, normalization, ReLU, and dropout, then adds the original states through a residual path.](assets/fig_model_block.png)

*Figure 2. The shared block for GCN, GraphSAGE and GAT. Residual connections and normalization can be turned off for the ablations.*

The graph convolution decides how a node uses its neighbors:

- **GCN** ([Kipf and Welling, 2017](https://arxiv.org/abs/1609.02907)): averages the features of the node and its neighbors, weighted by degree.
- **GraphSAGE** ([Hamilton et al., 2017](https://arxiv.org/abs/1706.02216)): averages the neighbor features and transforms the node's own features separately.
- **GAT** ([Veličković et al., 2018](https://arxiv.org/abs/1710.10903)): learns an attention weight for each neighbor; we use four attention heads.

In PyG the whole model is short:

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

Swapping `GCNConv` for `SAGEConv` or `GATConv(hidden, hidden // 4, heads=4)` gives the other two models. The three parts of the recipe each have one job:

- **Residual connection**: keeps a direct path for the current representation, so each block adds to it instead of replacing it.
- **BatchNorm**: normalizes the hidden activations.
- **Dropout**: randomly drops some activations during training. We tune dropout as part of the recipe, but we do not run a separate dropout ablation.

**What do we compare against?**

- **MLP**: the same structure, with linear layers instead of graph convolutions, so it never sees the graph.
- **LightGBM** ([Ke et al., 2017](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)): gradient-boosted trees on the raw node features.
- **LightGBM-NFA**: the harder baseline. It also receives the mean, maximum and minimum of each node's neighbor features, which tests whether simple neighbor summaries already capture the useful graph information.

**Fair tuning**

GCN, GraphSAGE, GAT and the MLP each get the same grid of eight configurations: hidden size {64, 128}, learning rate {0.001, 0.005} and dropout {0.2, 0.5}. We pick the configuration with the best validation AP on seed 0, then run it with five seeds.

Training uses full-batch Adam for up to 300 epochs. We keep the test AP from the epoch with the best validation AP, and stop after 50 epochs without improvement:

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

The [Colab notebook](https://colab.research.google.com/drive/15pYJBmefefnFs0Pyu6c6GgnG5hwr3XJ2) has the full setup; the snippets in this post show the main steps and reuse its imports and variables.

## Neighbor summaries set a strong baseline

The first comparison asks two questions: does graph information help, and does learning how to aggregate it help more than fixed summaries?

> **Short answer:** yes to both, but on `tolokers-2` most of the gain already comes from the fixed summaries.

![Random-split test AP for all models on each dataset. GCN and GAT exceed LightGBM-NFA on both; GraphSAGE does so only on artnet-exp. Stacking points are orange.](assets/fig_main_comparison.png)

*Figure 3. Random-split test AP, mean ± standard deviation over five seeds (GPS: three). Grey: no graph; dark grey: LightGBM-NFA; blue: classic GNNs; light blue: GPS; orange: stacking (ours). Each dataset has its own scale.*

On `tolokers-2`, plain LightGBM reaches **0.481 AP**. Adding neighbor summaries raises it to **0.615**. This jump is larger than the next step, switching to GCN, which reaches **0.642**. Much of the useful signal can already be reached through simple features built from the graph.

GCN and GAT beat LightGBM-NFA on both datasets. GraphSAGE does not always: its **0.602** on `tolokers-2` is below NFA's **0.615**. On `artnet-exp`, all three classic GNNs beat NFA's **0.479**, and GAT reaches **0.507**.

This makes the choice of baseline important. If we only compared with raw-feature models, the GNN advantage would look much larger.

**Can we trust these numbers?**

We compared our results with those reported in the GraphLand paper ([Bazhenov et al., 2025](https://arxiv.org/abs/2409.14500), Table 3a), which uses the same random split.

![Our test AP next to the AP reported by GraphLand for five models on each dataset; all pairs are within about 0.04.](assets/fig_sanity.png)

*Figure 4. Our test AP (filled) next to the AP reported by GraphLand (open), random split RH.*

All differences are within about 0.04 AP, and GraphLand also has GraphSAGE below LightGBM-NFA on `tolokers-2`. So our pipeline reproduces the benchmark, and the GraphSAGE exception is not caused by our setup.

## Which parts of the recipe help?

Next we test normalization, and how depth interacts with residual connections. This separates the model name from the choices around it.

### BatchNorm wins every comparison, by small margins

> **Short answer:** use BatchNorm; LayerNorm is not a safe replacement.

![BatchNorm has the highest mean test AP in all six dataset-model combinations; the plot also shows no normalization and LayerNorm.](assets/fig_norm.png)

*Figure 5. Normalization ablation, with residual connections kept. Markers show means; whiskers show standard deviations over five seeds.*

BatchNorm has the highest mean AP in all six dataset-model pairs. Its advantage over no normalization ranges from about **0.004 to 0.022 AP**. LayerNorm is at or below no normalization in five of the six pairs.

So BatchNorm is our default here. But the margins are small, some error bars overlap, and five seeds are not enough to call the differences statistically significant.

### Residual connections change what happens as GCN gets deeper

> **Short answer:** with residual connections, deeper GCNs stay as good or get better; without them, they get worse.

![GCN test AP at 2, 4, and 8 layers, with and without residual connections. Residual GCN improves on tolokers-2 and avoids the large decline seen without residuals on artnet-exp.](assets/fig_depth.png)

*Figure 6. GCN depth ablation with BatchNorm. Means and standard deviations over three seeds. The notebook also reports GraphSAGE.*

Without residual connections, GCN on `artnet-exp` drops from **0.469 at two layers to 0.424 at eight**. With residual connections, it goes from **0.486 to 0.496**. On `tolokers-2`, the residual version improves from **0.638 to 0.652** as depth grows, which is even better than our tuned three-layer model.

So residual connections make deeper GCNs useful in these experiments. AP alone does not show that they prevent over-smoothing (node states becoming too similar); easier optimization may also play a role. GraphSAGE is less sensitive in this sweep. One possible reason is its separate transform of the node's own features, but we did not test this directly.

## Our addition: can a tree give the GNN what it is missing?

The strong tree baselines suggest a simple idea of our own: let the GNN see a tree's prediction next to the original features. We call it **stacking**: we add one LightGBM probability to each node's input vector.

![Stacking creates one tree probability per node, using out-of-fold predictions for training nodes and a tree fitted on all training nodes for validation and test nodes. The probability is concatenated with the original features before the GNN.](assets/fig_stacking.png)

*Figure 7. Stacking, our addition: one extra feature, made differently for training nodes and held-out nodes. Graph edges enter the GNN as usual.*

**One trap**

The key detail is how we make predictions for training nodes. A tree fitted on a node's own label gives the GNN an input that is too easy, and the GNN learns to trust it too much. So we use **five-fold out-of-fold predictions**: each training node is scored by a tree fitted on the other four folds. Validation and test nodes are scored by a tree fitted on all training nodes.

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

> **Short answer:** stacking helps every GNN on `artnet-exp`, but not clearly on `tolokers-2`.

On `artnet-exp`, stacking improves GCN by **0.020 AP**, GraphSAGE by **0.017** and GAT by **0.012** (the orange points in Figure 3). GAT plus stacking reaches **0.519**, our best mean result on this dataset.

On `tolokers-2`, the changes are **−0.006, +0.006 and +0.010 AP** (computed from unrounded means). They are about as large as the seed-to-seed variation, so we see no clear benefit there.

**Why only one dataset?**

`artnet-exp` has 75 features and many users with very few neighbors, so a tree can find tabular signal that a small GNN does not fully use. `tolokers-2` has only 19 features, and plain LightGBM is far behind the GNNs there, so its prediction adds little. The degree analysis below fits this view.

### Node degree helps explain the difference

An overall score can hide which users benefit. We split the test nodes into four equal groups by degree and compare models inside each group.

![On artnet-exp, GAT trails raw-feature LightGBM in the lowest-degree group, while GAT plus stacking improves that group. GAT has a larger advantage over trees in the highest-degree group.](assets/fig_degree.png)

*Figure 8. `artnet-exp` test AP by degree quartile, seed 0. Nodes with the same degree can fall into neighboring groups. Compare models inside a group; AP across groups also depends on each group's label rate.*

In the lowest-degree group, where every node has one neighbor, GAT reaches **0.350**, below raw-feature LightGBM at **0.369**. Stacking raises GAT to **0.381**. In the highest-degree group, GAT already reaches **0.662**, compared with **0.509** for LightGBM and **0.596** for LightGBM-NFA.

This fits the idea that the tree feature helps the GNN where neighbor information is limited. It does not prove why stacking works: degree, feature quality and label rate can change together, and this analysis uses only one seed. On `tolokers-2`, GCN and GAT already beat both LightGBM models in every quartile, so the same explanation does not have to apply there.

## Is a graph transformer better?

> **Short answer:** not in our setup, but our comparison is limited.

We also test a GPS model with PyG's `GPSConv`, based on [Rampášek et al. (2022)](https://arxiv.org/abs/2205.12454). Each layer combines local GCN message passing with global Performer attention over all nodes:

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

Our three-layer model reaches **0.599** on `tolokers-2` and **0.461** on `artnet-exp`, below GCN, GAT and LightGBM-NFA (the light blue points in Figure 3). But it uses only one configuration and three seeds, without the same tuning budget and without positional or structural encodings. This result describes our setup; it does not show that tuned graph transformers are worse.

## A temporal split changes the picture

> **Short answer:** every model gets worse on newer nodes; on `artnet-exp` the GNNs still beat the trees, but their order changes.

We reuse the random-split configurations on the temporal split, without re-tuning. This shows how much of the result survives when the test nodes are newer.

![On artnet-exp, temporal-split AP is lower than random-split AP for every model shown. GCN plus stacking has the highest temporal-split mean.](assets/fig_split_rh_th.png)

*Figure 9. `artnet-exp`: random versus temporal split, mean ± standard deviation over five seeds. Both splits use the same model configurations.*

Every model loses about **0.07 to 0.10 AP** on `artnet-exp`. The classic GNNs still beat the tree baselines, but their order changes: on RH, GraphSAGE was slightly above GCN, and on TH it is slightly below. Among the models we ran on TH, **GCN plus stacking is best at 0.419 AP**. We only ran the GCN version of stacking on TH.

`tolokers-2` is harder to read. Its positive rate changes from **35.6% in training to 8.0% in validation and 8.6% in testing**, and the test AP standard deviation reaches **0.113**. We would not treat that ranking as stable. Also, AP depends on the positive rate, so the drop from RH to TH is not a pure measure of how much the models get worse.

## What we would take into the next project

For these two datasets, a classic GNN with residual connections, BatchNorm and dropout is a strong choice. Our results also suggest an order of work:

1. **Start with a graph-aware tree baseline.** Neighbor summaries capture a lot of signal, especially on `tolokers-2`.
2. **Then compare a modest GCN or GAT with a clear validation protocol.** Residual connections matter when you try deeper models; BatchNorm was the best normalization in our setup.
3. **Try an out-of-fold tree feature, and check who benefits.** The gain on `artnet-exp` is worth a look, but the mixed result on `tolokers-2` shows that stacking is not an automatic improvement.

**Limitations**

- Two mid-size binary classification tasks only.
- A small tuning grid and full-batch models.
- No separate dropout ablation and no direct test of why stacking works; GPS did not get the same tuning budget.
- The `tolokers-2` temporal results are unstable (see above).

## Code and reproducibility

The [Colab notebook](https://colab.research.google.com/drive/15pYJBmefefnFs0Pyu6c6GgnG5hwr3XJ2) contains all experiments and the full result tables. This post uses our saved log of **362 runs**, including the tuning grid. The main comparison, stacking, normalization and temporal experiments use five seeds; depth and GPS use three; the degree analysis uses seed 0.

The notebook runs in `QUICK = True` mode by default (1 seed, 30 epochs), which only checks that the code works; those numbers are not the reported results. Set `QUICK = False` for the full setting, or upload `results.jsonl` and `degree_quartiles.csv` to rebuild the reported numbers in Section 8.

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
