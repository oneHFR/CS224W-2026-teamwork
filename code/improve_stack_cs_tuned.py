"""Round 2: (1) tune C&S on val; (2) stacking: out-of-fold GBDT probability as an extra GNN input."""
import sys, json, time, itertools, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.datasets import GraphLandDataset
from torch_geometric.nn import GCNConv, CorrectAndSmooth
from sklearn.metrics import average_precision_score as AP
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import StratifiedKFold
torch.set_num_threads(2); name, mode, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); torch.manual_seed(seed)
d = GraphLandDataset('data', name, 'RH')[0]; x = d.x.float(); y = d.y.view(-1).long(); ei = d.edge_index
tr, va, te = d.train_mask, d.val_mask, d.test_mask
if mode == 'stack':  # OOF probs on train nodes, full-train model probs elsewhere -> no label leakage
    X, Y = x.numpy(), y.numpy(); idx = np.where(tr.numpy())[0]; g = np.zeros(len(Y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(idx, Y[idx]):
        g[idx[b]] = H(max_iter=300, random_state=seed).fit(X[idx[a]], Y[idx[a]]).predict_proba(X[idx[b]])[:, 1]
    rest = ~tr.numpy(); g[rest] = H(max_iter=300, random_state=seed).fit(X[idx], Y[idx]).predict_proba(X[rest])[:, 1]
    x = torch.cat([x, torch.tensor(g, dtype=torch.float).view(-1, 1)], 1)
class Net(nn.Module):
    def __init__(s, h=64, L=3):
        super().__init__(); s.inp = nn.Linear(x.size(1), h); s.out = nn.Linear(h, 2)
        s.c = nn.ModuleList(GCNConv(h, h) for _ in range(L)); s.n = nn.ModuleList(nn.BatchNorm1d(h) for _ in range(L))
    def forward(s, x, ei):
        h = s.inp(x)
        for c, n in zip(s.c, s.n): h = h + F.dropout(F.relu(n(c(h, ei))), 0.5, s.training)
        return s.out(h)
ap = lambda p, m: AP(y[m].numpy(), p[m][:, 1].numpy())
net = Net(); opt = torch.optim.Adam(net.parameters(), lr=5e-3); best, bad, t0 = -1, 0, time.time()
for ep in range(200):
    net.train(); opt.zero_grad(); F.cross_entropy(net(x, ei)[tr], y[tr]).backward(); opt.step()
    net.eval()
    with torch.no_grad(): p = net(x, ei).softmax(-1)
    v = ap(p, va)
    if v > best: best, bp, bad = v, p.clone(), 0
    else:
        bad += 1
        if bad >= 50: break
r = dict(data=name, mode=mode, seed=seed, val=best, test=ap(bp, te))
if mode == 'base':  # grid-search C&S on val
    ys = F.one_hot(y, 2).float(); cs_best = (best, None, ap(bp, te))
    for ca, sa, L in itertools.product([0.1, 0.3, 0.5, 0.8], [0.1, 0.3, 0.5, 0.8], [1, 3, 10]):
        cs = CorrectAndSmooth(L, ca, L, sa, autoscale=True)
        out = cs.smooth(cs.correct(bp, ys[tr], tr, ei), ys[tr], tr, ei)
        if ap(out, va) > cs_best[0]: cs_best = (ap(out, va), (ca, sa, L), ap(out, te))
    r.update(cs_val=cs_best[0], cs_cfg=cs_best[1], cs_test=cs_best[2])
r['secs'] = round(time.time() - t0); print(json.dumps(r)); open('improve2.jsonl', 'a').write(json.dumps(r) + '\n')
