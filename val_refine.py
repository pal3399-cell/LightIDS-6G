"""Validation test of global leaf refinement (two splits). Usage: python3 val_refine.py <dataset> <data_dir> <settings_v2.json>"""
import os
import sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import lightids as L, boost as B, refine as RF
from datasets import LOADERS
ds, ddir, sf = sys.argv[1:4]; S = json.load(open(sf))
X, y, N, cat = LOADERS[ds](ddir); C = len(N)
res = {}
for vs in (0, 1):
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=vs)
    Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=vs)
    pp = L.Preprocessor(cat, "quantile"); Uf, Uv = B.to_grid(pp.fit_transform(Xf)), B.to_grid(pp.transform(Xv))
    for name, hp in (("S", dict(depth=S["depth"], eta=S["eta"], rounds=S["rounds"], beta=S["beta"])),
                     ("A", dict(depth=S["A"]["depth"], eta=S["A"]["eta"], rounds=S["A"]["rounds"], beta=S["A"]["beta"]))):
        bst = B.train(Uf, yf, C, vs, **hp)
        p0 = bst.predict(xgb.DMatrix(Uv)).argmax(1)
        res.setdefault(f"{name} boosted", []).append((accuracy_score(yv, p0), f1_score(yv, p0, average="macro")))
        w = B.class_weights(yf, C, hp["beta"]) if hp["beta"] else None
        for mode in ("scalar", "vector"):
            for lam in (1.0, 10.0, 100.0):
                t = time.time(); pred, nl = RF.refine(bst, Uf, yf, C, w=w, lam=lam, mode=mode)
                p = pred(Uv).argmax(1)
                res.setdefault(f"{name} {mode} lam={lam}", []).append((accuracy_score(yv, p), f1_score(yv, p, average="macro")))
                print(ds, vs, name, mode, lam, round(100 * accuracy_score(yv, p), 4), "vs", round(100 * accuracy_score(yv, p0), 4), round(time.time() - t), "s", flush=True)
for k, v in res.items():
    print(f"{k:28s} acc={100*np.mean([a for a,_ in v]):.4f} mf1={np.mean([m for _,m in v]):.4f} per-split={[round(100*a,4) for a,_ in v]}")
