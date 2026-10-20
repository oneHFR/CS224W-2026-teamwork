"""Classic GNNs (GCN / SAGE / GAT) with the 'tricks' from Luo et al. (NeurIPS 2024):
residual connections, normalization, dropout. Full-batch node classification.

Usage: python run.py --data roman-empire --model gcn --res 1 --norm bn --layers 5
"""
import argparse, json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
from sklearn.metrics import roc_auc_score, average_precision_score

p = argparse.ArgumentParser()
p.add_argument('--data', default='roman-empire')
p.add_argument('--split', default='RH')        # GraphLand split
p.add_argument('--fold', type=int, default=0)  # heterophilous split index
p.add_argument('--model', default='gcn')
p.add_argument('--layers', type=int, default=5)
p.add_argument('--hidden', type=int, default=256)
p.add_argument('--dropout', type=float, default=0.5)
p.add_argument('--res', type=int, default=1)
p.add_argument('--norm', default='bn')         # bn | ln | none
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--epochs', type=int, default=500)
p.add_argument('--patience', type=int, default=100)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--out', default='results.jsonl')
p.add_argument("--threads", type=int, default=4)
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.set_num_threads(a.threads)

HETERO = ['roman-empire', 'amazon-ratings', 'minesweeper', 'tolokers', 'questions']
if a.data in HETERO:
    from torch_geometric.datasets import HeterophilousGraphDataset
    d = HeterophilousGraphDataset('data', a.data)[0]
    tr, va, te = (m[:, a.fold] for m in (d.train_mask, d.val_mask, d.test_mask))
else:
    from torch_geometric.datasets import GraphLandDataset
    d = GraphLandDataset('data', a.data, a.split)[0]
    tr, va, te = d.train_mask, d.val_mask, d.test_mask
x = d.x.float(); y = d.y.long().view(-1); ei = d.edge_index
lab = y >= 0
tr, va, te = tr & lab, va & lab, te & lab
C = int(y[lab].max()) + 1
binary = C == 2


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.inp = nn.Linear(x.size(1), a.hidden)
        mk = {'gcn': lambda: GCNConv(a.hidden, a.hidden),
              'sage': lambda: SAGEConv(a.hidden, a.hidden),
              'gat': lambda: GATConv(a.hidden, a.hidden // 4, heads=4),
              'mlp': lambda: nn.Linear(a.hidden, a.hidden)}[a.model]
        s.convs = nn.ModuleList(mk() for _ in range(a.layers))
        nm = {'bn': lambda: nn.BatchNorm1d(a.hidden), 'ln': lambda: nn.LayerNorm(a.hidden),
              'none': lambda: nn.Identity()}[a.norm]
        s.norms = nn.ModuleList(nm() for _ in range(a.layers))
        s.out = nn.Linear(a.hidden, C)

    def forward(s, x, ei):
        h = s.inp(x)
        for conv, nm in zip(s.convs, s.norms):
            z = conv(h) if a.model == 'mlp' else conv(h, ei)
            z = F.dropout(F.relu(nm(z)), a.dropout, s.training)
            h = h + z if a.res else z
        return s.out(h)


def score(logits, m):
    if binary:
        pr = logits[m].softmax(-1)[:, 1].numpy(); t = y[m].numpy()
        return {'auc': roc_auc_score(t, pr), 'ap': average_precision_score(t, pr)}
    return {'acc': float((logits[m].argmax(-1) == y[m]).float().mean())}


key = 'ap' if binary else 'acc'
net = Net(); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
best, best_te, bad, t0 = -1, None, 0, time.time()
for ep in range(a.epochs):
    net.train(); opt.zero_grad()
    F.cross_entropy(net(x, ei)[tr], y[tr]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        lo = net(x, ei)
    v = score(lo, va)
    if v[key] > best:
        best, best_te, bad = v[key], score(lo, te), 0
    else:
        bad += 1
        if bad >= a.patience:
            break
r = dict(vars(a), val=best, test=best_te, epochs_run=ep + 1, secs=round(time.time() - t0, 1),
         n=int(x.size(0)), m=int(ei.size(1)), f=int(x.size(1)), C=C)
print(json.dumps(r))
open(a.out, 'a').write(json.dumps(r) + '\n')
