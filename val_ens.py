"""Validation test of seed-averaged grid-boosted ensembles (bagged boosting) against a single model of the same total size.
Two validation splits; K models with different row/feature subsamples, scores (margins) averaged.
Usage: python3 val_ens.py <dataset> <data_dir> <settings_v2.json> <out.json>"""
import os
import sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import lightids as L, boost as B
from datasets import LOADERS

ds, ddir, sf, out = sys.argv[1:5]
S = json.load(open(sf))
X, y, N, cat = LOADERS[ds](ddir); C = len(N)
R = {}
for vs in (0, 1):
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=vs)
    Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=vs)
    pp = L.Preprocessor(cat, "quantile"); Uf, Uv = B.to_grid(pp.fit_transform(Xf)), B.to_grid(pp.transform(Xv)); dv = xgb.DMatrix(Uv)
    for name, hp in (("S", dict(depth=S["depth"], eta=S["eta"], rounds=S["rounds"], beta=S["beta"])),
                     ("A", dict(depth=S["A"]["depth"], eta=S["A"]["eta"], rounds=S["A"]["rounds"], beta=S["A"]["beta"]))):
        t = time.time(); margins = []
        for k in range(5):
            bst = B.train(Uf, yf, C, 100 * vs + k, **hp); margins.append(bst.predict(dv, output_margin=True).reshape(len(yv), C))
        for K in (1, 3, 5):
            p = np.mean(margins[:K], 0).argmax(1)
            R.setdefault(f"{name} x{K}", []).append(dict(acc=float(accuracy_score(yv, p)), mf1=float(f1_score(yv, p, average="macro"))))
        for K in (3, 5):  # single model with the same total number of trees
            bst = B.train(Uf, yf, C, 100 * vs, **{**hp, "rounds": hp["rounds"] * K}); p = bst.predict(dv).argmax(1)
            R.setdefault(f"{name} single {K}x rounds", []).append(dict(acc=float(accuracy_score(yv, p)), mf1=float(f1_score(yv, p, average="macro"))))
        print(ds, vs, name, round(time.time() - t), "s", flush=True)
summ = {k: dict(acc=float(np.mean([r["acc"] for r in v])), mf1=float(np.mean([r["mf1"] for r in v])), per_split=[r["acc"] for r in v]) for k, v in R.items()}
json.dump(summ, open(out, "w"), indent=1)
for k, v in summ.items(): print(f"{k:24s} acc={100*v['acc']:.4f} mf1={v['mf1']:.4f} {[round(100*a,4) for a in v['per_split']]}")
