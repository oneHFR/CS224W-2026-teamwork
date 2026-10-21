"""Quick check of two improvements on top of GCN+res+BN: (b) NFA input features, (c) Correct&Smooth."""
import sys, json, time, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.datasets import GraphLandDataset
from torch_geometric.nn import GCNConv, CorrectAndSmooth
from torch_geometric.utils import scatter
from sklearn.metrics import average_precision_score as AP
torch.set_num_threads(2); name, nfa, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); torch.manual_seed(seed)
d = GraphLandDataset('data', name, 'RH')[0]; x = d.x.float(); y = d.y.view(-1).long(); ei = d.edge_index
if nfa:  # mean / max / min of 1-hop neighbour features
    src, dst = ei
    x = torch.cat([x] + [scatter(x[src], dst, 0, dim_size=x.size(0), reduce=r) for r in ('mean', 'max', 'min')], 1)
tr, va, te = d.train_mask, d.val_mask, d.test_mask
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
r = dict(data=name, nfa=nfa, seed=seed, val=best, test=ap(bp, te))
cs = CorrectAndSmooth(num_correction_layers=50, correction_alpha=0.5, num_smoothing_layers=50, smoothing_alpha=0.8, autoscale=True)
ys = F.one_hot(y, 2).float()
out = cs.smooth(cs.correct(bp, ys[tr], tr, ei), ys[tr], tr, ei)
r.update(cs_val=ap(out, va), cs_test=ap(out, te), secs=round(time.time() - t0))
print(json.dumps(r)); open('improve.jsonl', 'a').write(json.dumps(r) + '\n')
