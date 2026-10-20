<!--
Final deliverable (due Thu 2026-12-10): Medium blog post + Google Colab. Worth 80% of the project grade.
The final report is NOT LaTeX: write the post in Medium, keeping this file as the source draft.
Grading (Project 1 rubric) is noted next to each section as [points].
- Blog 50: motivation & data/task 10, models 10, insights + results 10, figures 10, PyG code snippets 10
- Colab 25: code correctness/design 15, documentation 10
- Medium account name 5 (put it on the submission)
Lines marked TODO still need writing or numbers.
-->

# Are Classic GNNs Still Strong Baselines on Industrial Graphs?

*By TODO names — Stanford CS224W course project, Autumn 2026*

**TL;DR.** TODO (3 sentences, written last): the question, the answer, the one surprising finding.

## 1. Motivation: catching bad actors with graphs  [Motivation & data/task, 10]

- Hook: a crowdsourcing platform has to find fraudulent workers, and an art social network has to find creators of explicit content. Both are "find the few bad nodes" problems.
- Why a graph: fraudsters take the same tasks, and similar creators follow each other, so neighbors carry signal that a user's own features miss.
- The debate: graph transformers vs. classic GNNs. Luo et al. (NeurIPS 2024) say three simple tricks make GCN/GraphSAGE/GAT as good as transformers, but they tested on academic benchmarks.
- Our question: does that hold on real industrial graphs (GraphLand, NeurIPS 2025), where tabular models such as gradient boosting are tough competitors?
- Figure 1: TODO schematic of the two graphs (users as nodes, task co-work / subscriptions as edges, flagged users in red).

## 2. The data: two industrial graphs from GraphLand  [Motivation & data/task]

- tolokers-2: 11,758 workers, 519,000 edges (avg. degree 88), 16 features, 21.8% positive.
- artnet-exp: 50,405 users, 280,348 edges (avg. degree 11), 75 features, 10.0% positive.
- Task: binary node classification; metric: average precision (explain why AP, not accuracy, under class imbalance).
- Split: random 50/25/25 (RH); temporal split (TH) later in the post.
- Code snippet 1: loading with `GraphLandDataset` and inspecting the `Data` object.
- Figure 2: TODO degree distributions of both graphs (log–log), one dense and one sparse.

## 3. Models: classic GNNs and three simple tricks  [Appropriateness & explanation of models, 10]

- One short paragraph each on GCN, GraphSAGE and GAT, with the message-passing equation (link to the CS224W lectures).
- The three tricks and why each should matter here:
  - Residual connections keep each node's own (very informative) tabular features.
  - Normalization (BatchNorm vs. LayerNorm) stabilizes training on features with very different scales.
  - Dropout regularizes.
- Figure 3: TODO diagram of one GNN block (conv, then norm, ReLU, dropout, plus the skip connection).
- Code snippet 2: the `Net` class with `res` / `norm` switches (from the Colab).
- Baselines: MLP (graph removed), gradient-boosted trees, LightGBM-NFA (neighbor feature aggregation), GPS graph transformer.
- Code snippet 3: swapping the conv layer (`GCNConv` / `SAGEConv` / `GATConv`) in one line.

## 4. Results  [Insights + results, 10; Figures, 10]

Rubric's 10/10 requires multiple analyses: ablations, multiple architectures, and performance across data subsets. Each of the following is one analysis.

### 4.1 Do the tricks help? (2×2 ablation per model)
- Table: test AP mean ± std, 3 models × {plain, +res, +BN, +both} × 2 datasets. TODO numbers.
- Figure 4: TODO grouped bar chart of the same.
- Preliminary finding to confirm: res + BN best in 5 of 6 pairs; residual helps more than BN; BN alone hurts GAT on tolokers-2; GraphSAGE barely moves (it already has a separate self term).

### 4.2 GNNs vs. graph-free and graph-aware tabular models
- MLP vs. trees vs. LightGBM-NFA vs. best GNN vs. GPS. TODO.

### 4.3 BatchNorm or LayerNorm?
- TODO.

### 4.4 Going deeper: residuals and over-smoothing
- Figure 5: TODO AP vs. depth (2/4/8) with and without residuals.

### 4.5 Under distribution shift (temporal split)
- RH vs. TH. TODO.

### 4.6 Who benefits from message passing? (degree buckets)
- Figure 6: TODO AP by node-degree bucket, GNN vs. MLP.

## 5. Takeaways  [Insights]

- TODO 3–4 bullets: when the classic-GNN recipe transfers, when it doesn't, and practical advice for practitioners.
- Limitations: two datasets, compute budget.

## 6. Try it yourself

- Colab: TODO link (set sharing to "anyone with the link").
- References: Luo et al. 2024; Bazhenov et al. 2025; Kipf & Welling 2017; Hamilton et al. 2017; Veličković et al. 2018; Rampášek et al. 2022; Ke et al. 2017; Fey & Lenssen 2019.

<!--
Colab checklist (25 pts):
[ ] Runs top to bottom on a fresh T4 runtime
[ ] Sections mirror the blog: data, model, training loop, ablations, figures
[ ] Every class/function has a docstring; non-obvious lines commented
[ ] Seeds fixed; results table printed at the end
[ ] Same code snippets as in the post
-->
