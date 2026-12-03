"""Final-report experiments for the CS224W project "Classic GNNs on Industrial Graphs".

Written by Claude (2026-11-30) on top of the milestone notebook (same model, data and
training loop), to run the "Remaining plan" of the milestone:

  E1  equal tuning of GCN / GraphSAGE / GAT / MLP (+res +BN), then 5 seeds of the best config
  E2  stacking (LightGBM out-of-fold probability as an extra input feature), 5 seeds
  E3  normalization: none vs BatchNorm vs LayerNorm (with residual), 5 seeds
  E4  depth 2 / 4 / 8, with and without residual, 3 seeds
  E5  temporal split TH (GraphLand's time-based 50/25/25 split)
  E6  GPS graph transformer (PyG GPSConv, performer attention), 3 seeds
  E7  test AP by node-degree quartile (from saved predictions)

Every finished run is appended to results.jsonl, so the script can be stopped and resumed.
Usage:  python final_experiments.py [--workers 3] [--only E1,E2]
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results.jsonl')
PRED_DIR = os.path.join(HERE, 'preds')
DATASETS = ['tolokers-2', 'artnet-exp']
SEEDS5, SEEDS3 = [0, 1, 2, 3, 4], [0, 1, 2]
BASE = dict(hidden=64, layers=3, dropout=0.5, lr=5e-3, norm='bn', res=True)
GRID = [dict(hidden=h, lr=lr, dropout=p) for h, lr, p in product([64, 128], [1e-3, 5e-3], [0.2, 0.5])]
EPOCHS, PATIENCE = 300, 50

_DATA = {}


# ---------------------------------------------------------------- data
def load(name, split):
    """Load one GraphLand dataset (cached per worker process). Missing feature values become 0."""
    import torch
    from torch_geometric.datasets import GraphLandDataset
    key = (name, split)
    if key not in _DATA:
        d = GraphLandDataset(root=os.path.join(HERE, 'data'), name=name, split=split)[0]
        d.x = torch.nan_to_num(d.x.float())
        d.y = d.y.view(-1).long()
        _DATA[key] = d
    return _DATA[key]


def nfa_features(d):
    """Node features concatenated with the mean / max / min of the 1-hop neighbors' features."""
    import torch
    from torch_geometric.utils import scatter
    src, dst = d.edge_index
    aggs = [scatter(d.x[src], dst, dim=0, dim_size=d.num_nodes, reduce=r) for r in ['mean', 'max', 'min']]
    return torch.cat([d.x] + aggs, dim=1)


def oof_tree_feature(d, seed, folds=5):
    """LightGBM probability as one extra feature: out-of-fold for training nodes (no label leak),
    a model trained on all training nodes for validation and test nodes."""
    import lightgbm as lgb
    import torch
    from sklearn.model_selection import StratifiedKFold
    X, y = d.x.numpy(), d.y.numpy()
    tr = np.where(d.train_mask.numpy())[0]
    rest = np.setdiff1d(np.arange(len(y)), tr)
    params = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=seed, verbose=-1, n_jobs=2)
    g = np.zeros(len(y), dtype=np.float32)
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed).split(tr, y[tr]):
        g[tr[b]] = lgb.LGBMClassifier(**params).fit(X[tr[a]], y[tr[a]]).predict_proba(X[tr[b]])[:, 1]
    g[rest] = lgb.LGBMClassifier(**params).fit(X[tr], y[tr]).predict_proba(X[rest])[:, 1]
    return torch.cat([d.x, torch.tensor(g).view(-1, 1)], dim=1)


# ---------------------------------------------------------------- models
def build_model(in_dim, conv, hidden, layers, dropout, norm, res):
    """Linear encoder -> `layers` blocks -> linear head. One block:
    h <- h + Dropout(ReLU(Norm(CONV(h)))) (residual optional), as in the milestone (Eq. 1).
    conv='gps' uses PyG's GPSConv (local GCN + global performer attention; it has its own
    residual and norm inside, so `norm` and `res` are ignored)."""
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GATConv, GCNConv, GPSConv, SAGEConv

    class ClassicGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(in_dim, hidden)
            make = {
                'gcn': lambda: GCNConv(hidden, hidden),
                'sage': lambda: SAGEConv(hidden, hidden),
                'gat': lambda: GATConv(hidden, hidden // 4, heads=4),
                'mlp': lambda: nn.Linear(hidden, hidden),
                'gps': lambda: GPSConv(hidden, GCNConv(hidden, hidden), heads=4, dropout=dropout,
                                       attn_type='performer'),
            }[conv]
            self.convs = nn.ModuleList(make() for _ in range(layers))
            mk_norm = {'bn': lambda: nn.BatchNorm1d(hidden), 'ln': lambda: nn.LayerNorm(hidden),
                       'none': lambda: nn.Identity()}[norm]
            self.norms = nn.ModuleList(mk_norm() for _ in range(layers))
            self.head = nn.Linear(hidden, 2)

        def forward(self, x, edge_index):
            h = self.encoder(x)
            for c, n in zip(self.convs, self.norms):
                if conv == 'gps':
                    h = c(h, edge_index)
                    continue
                z = c(h) if conv == 'mlp' else c(h, edge_index)
                z = F.dropout(F.relu(n(z)), dropout, self.training)
                h = h + z if res else z
            return self.head(h)

    return ClassicGNN()


# ---------------------------------------------------------------- one run
def scores(p, y, mask):
    from sklearn.metrics import average_precision_score, roc_auc_score
    return float(average_precision_score(y[mask], p[mask])), float(roc_auc_score(y[mask], p[mask]))


def run_job(job):
    """Train / evaluate one configuration; return a result dict. Test metrics are taken at the
    epoch with the best validation AP (early stopping, patience 50)."""
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(job.get('threads', 3))
    t0 = time.time()
    d = load(job['dataset'], job['split'])
    y = d.y.numpy()
    tr, va, te = d.train_mask.numpy(), d.val_mask.numpy(), d.test_mask.numpy()
    model = job['model']

    if model in ('lgb', 'lgb-nfa'):
        import lightgbm as lgb
        X = (nfa_features(d) if model == 'lgb-nfa' else d.x).numpy()
        clf = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=63, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.8, random_state=job['seed'],
                                 verbose=-1, n_jobs=job.get('threads', 3))
        clf.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric='average_precision',
                callbacks=[lgb.early_stopping(100, verbose=False)])
        p = clf.predict_proba(X)[:, 1]
        val_ap, _ = scores(p, y, va)
        test_ap, test_auc = scores(p, y, te)
        out = dict(val_ap=val_ap, test_ap=test_ap, test_auc=test_auc, epochs=int(clf.best_iteration_ or 0))
        best_p = p
    else:
        torch.manual_seed(job['seed']); np.random.seed(job['seed'])
        x = oof_tree_feature(d, job['seed']) if job.get('stack') else d.x
        net = build_model(x.size(1), model, job['hidden'], job['layers'], job['dropout'], job['norm'], job['res'])
        opt = torch.optim.Adam(net.parameters(), lr=job['lr'])
        trm = torch.from_numpy(tr)
        best_val, best, best_p, bad, epoch = -1.0, None, None, 0, 0
        for epoch in range(EPOCHS):
            net.train(); opt.zero_grad()
            loss = F.cross_entropy(net(x, d.edge_index)[trm], d.y[trm])
            loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                p = net(x, d.edge_index).softmax(-1)[:, 1].numpy()
            v, _ = scores(p, y, va)
            if v > best_val:
                best_val, best, best_p, bad = v, scores(p, y, te), p, 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        out = dict(val_ap=best_val, test_ap=best[0], test_auc=best[1], epochs=epoch + 1)

    if job.get('save_pred'):
        os.makedirs(PRED_DIR, exist_ok=True)
        np.save(os.path.join(PRED_DIR, job_key(job).replace('|', '__') + '.npy'), best_p.astype(np.float32))
    return {**{k: v for k, v in job.items() if k != 'threads'}, **out, 'secs': round(time.time() - t0, 1)}


# ---------------------------------------------------------------- bookkeeping
def job_key(j):
    keys = ['exp', 'dataset', 'split', 'model', 'hidden', 'layers', 'dropout', 'lr', 'norm', 'res', 'stack', 'seed']
    return '|'.join(str(j.get(k)) for k in keys)


def done_keys():
    if not os.path.exists(RESULTS):
        return set()
    with open(RESULTS) as f:
        return {job_key(json.loads(l)) for l in f if l.strip()}


def load_results():
    if not os.path.exists(RESULTS):
        return []
    with open(RESULTS) as f:
        return [json.loads(l) for l in f if l.strip()]


def run_all(jobs, workers, label):
    done = done_keys()
    todo = [j for j in jobs if job_key(j) not in done]
    print(f'[{label}] {len(jobs)} jobs, {len(todo)} to run', flush=True)
    if not todo:
        return
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(run_job, {**j, 'threads': max(1, 9 // workers)}): j for j in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:  # keep going; record the failure
                j = futs[f]
                print(f'  FAILED {job_key(j)}: {e}', flush=True)
                continue
            with open(RESULTS, 'a') as fh:
                fh.write(json.dumps(r) + '\n')
            print(f'  [{label} {i}/{len(todo)}] {r["dataset"]:10s} {r["split"]} {r["model"]:7s} '
                  f'h={r.get("hidden")} L={r.get("layers")} p={r.get("dropout")} lr={r.get("lr")} '
                  f'norm={r.get("norm")} res={r.get("res")} stack={r.get("stack")} seed={r["seed"]} '
                  f'val={r["val_ap"]:.3f} test={r["test_ap"]:.3f} ({r["secs"]}s)', flush=True)


def nn_job(exp, ds, model, cfg, seed, split='RH', **kw):
    j = dict(exp=exp, dataset=ds, split=split, model=model, seed=seed, stack=False)
    j.update({**BASE, **cfg, **kw})
    return j


def best_configs():
    """Best (hidden, lr, dropout) per (dataset, model) from the E1 grid, by validation AP."""
    best = {}
    for r in load_results():
        if r['exp'] != 'E1-grid':
            continue
        k = (r['dataset'], r['model'])
        if k not in best or r['val_ap'] > best[k]['val_ap']:
            best[k] = r
    return {k: dict(hidden=v['hidden'], lr=v['lr'], dropout=v['dropout']) for k, v in best.items()}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--only', default='E1,E2,E5,E3,E6,E4')
    a = ap.parse_args()
    only = a.only.split(',')
    models = ['gcn', 'sage', 'gat', 'mlp']

    if 'E1' in only:
        run_all([nn_job('E1-grid', ds, m, g, 0) for ds in DATASETS for m in models for g in GRID], a.workers, 'E1 grid')
    best = best_configs()
    print('best configs:', json.dumps({f'{k[0]}/{k[1]}': v for k, v in best.items()}), flush=True)

    if 'E1' in only:
        jobs = [nn_job('E1-final', ds, m, best[(ds, m)], s, save_pred=(s == 0)) for ds in DATASETS for m in models for s in SEEDS5]
        jobs += [dict(exp='E1-final', dataset=ds, split='RH', model=m, seed=s, save_pred=(s == 0))
                 for ds in DATASETS for m in ['lgb', 'lgb-nfa'] for s in SEEDS5]
        run_all(jobs, a.workers, 'E1 final')
    if 'E2' in only:
        run_all([nn_job('E2-stack', ds, m, best[(ds, m)], s, stack=True, save_pred=(s == 0))
                 for ds in DATASETS for m in ['gcn', 'sage', 'gat'] for s in SEEDS5], a.workers, 'E2 stacking')
    if 'E5' in only:
        jobs = [nn_job('E5-TH', ds, m, best[(ds, m)], s, split='TH') for ds in DATASETS for m in models for s in SEEDS5]
        jobs += [nn_job('E5-TH', ds, 'gcn', best[(ds, 'gcn')], s, split='TH', stack=True) for ds in DATASETS for s in SEEDS5]
        jobs += [dict(exp='E5-TH', dataset=ds, split='TH', model=m, seed=s)
                 for ds in DATASETS for m in ['lgb', 'lgb-nfa'] for s in SEEDS5]
        run_all(jobs, a.workers, 'E5 temporal split')
    if 'E3' in only:
        run_all([nn_job('E3-norm', ds, m, best[(ds, m)], s, norm=n)
                 for ds in DATASETS for m in ['gcn', 'sage', 'gat'] for n in ['none', 'ln'] for s in SEEDS5],
                a.workers, 'E3 norm')
    if 'E6' in only:
        run_all([nn_job('E6-gps', ds, 'gps', dict(hidden=64, lr=1e-3, dropout=0.2), s) for ds in DATASETS for s in SEEDS3],
                a.workers, 'E6 GPS')
    if 'E4' in only:
        run_all([nn_job('E4-depth', ds, m, best[(ds, m)], s, layers=L, res=r)
                 for ds in DATASETS for m in ['gcn', 'sage'] for L in [2, 4, 8] for r in [True, False] for s in SEEDS3],
                a.workers, 'E4 depth')


if __name__ == '__main__':
    main()
