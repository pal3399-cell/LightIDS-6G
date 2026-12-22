"""Exploration on the validation split (seed 0): accuracy vs size for boosted students on an 8-bit input grid."""
import os
import sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import lightids as L
from datasets import LOADERS

ds, ddir = sys.argv[1], sys.argv[2]
X, y, NAMES, cat = LOADERS[ds](ddir)
C = len(NAMES)
Xtr_raw, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
Xf_raw, Xv_raw, yf, yv = train_test_split(Xtr_raw, ytr, test_size=0.2, stratify=ytr, random_state=0)
pp = L.Preprocessor(cat, "quantile")
Xf, Xv = pp.fit_transform(Xf_raw), pp.transform(Xv_raw)
Qf, Qv = np.round(Xf * 255), np.round(Xv * 255)   # 8-bit input grid (uint8 levels)


def size_of(bst):
    nodes = leaves = 0
    for t in bst.get_dump(dump_format="json"):
        s = t.count('"leaf"'); leaves += s; nodes += t.count('"split"')
    return 8 + nodes * 4 + leaves * 2, nodes + leaves


def run(depth, rounds, eta, cw=0.0, mcw=1):
    w = None
    if cw:
        cnt = np.bincount(yf, minlength=C); w = (cnt.max() / cnt) ** cw; w = w[yf]
    p = dict(objective="multi:softprob", num_class=C, max_depth=depth, eta=eta, tree_method="hist", max_bin=256,
             min_child_weight=mcw, subsample=0.8, colsample_bytree=0.8, nthread=2, seed=0, eval_metric="mlogloss")
    bst = xgb.train(p, xgb.DMatrix(Qf, label=yf, weight=w), rounds)
    pv = bst.predict(xgb.DMatrix(Qv)).argmax(1)
    b, n = size_of(bst)
    return dict(depth=depth, rounds=rounds, eta=eta, cw=cw, acc=accuracy_score(yv, pv), mf1=f1_score(yv, pv, average="macro"), kb=b / 1024, nodes=n)


grid = [(8, 400, 0.1), (6, 100, 0.3), (4, 100, 0.3), (6, 50, 0.3), (5, 60, 0.3), (8, 60, 0.3), (6, 100, 0.3, 0.5), (4, 200, 0.3), (6, 200, 0.2)]
for g in grid:
    t = time.time(); r = run(*g); r["s"] = round(time.time() - t)
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
