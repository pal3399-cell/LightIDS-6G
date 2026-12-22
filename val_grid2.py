"""Extended budget search on TWO validation splits (seeds 0 and 1): depth-wise and leaf-wise growth, L2 penalty, feature sampling.
Usage: python3 val_grid2.py <dataset> <data_dir> <out.jsonl>   (appends; resumes by config key)"""
import sys, json, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import lightids as L, boost as B
from datasets import LOADERS

ds, ddir, out = sys.argv[1:4]
X, y, NAMES, cat = LOADERS[ds](ddir); C = len(NAMES)
CFG = [dict(gp="depthwise", depth=4, eta=0.3, beta=0.0, cs=0.8, lam=1, R=300),
       dict(gp="depthwise", depth=6, eta=0.1, beta=0.0, cs=0.8, lam=1, R=600),
       dict(gp="depthwise", depth=4, eta=0.1, beta=0.0, cs=1.0, lam=1, R=600),
       dict(gp="depthwise", depth=6, eta=0.1, beta=0.0, cs=0.8, lam=5, R=600),
       dict(gp="depthwise", depth=8, eta=0.1, beta=0.0, cs=0.8, lam=1, R=400),
       dict(gp="lossguide", leaves=15, eta=0.1, beta=0.0, cs=0.8, lam=1, R=600),
       dict(gp="lossguide", leaves=31, eta=0.1, beta=0.0, cs=0.8, lam=1, R=600),
       dict(gp="lossguide", leaves=31, eta=0.1, beta=0.25, cs=0.8, lam=1, R=600),
       dict(gp="lossguide", leaves=31, eta=0.1, beta=0.0, cs=1.0, lam=5, R=600)]
if ds == "nslkdd":
    CFG += [dict(gp="depthwise", depth=6, eta=0.1, beta=0.25, cs=0.8, lam=1, R=600), dict(gp="depthwise", depth=4, eta=0.3, beta=0.25, cs=0.8, lam=1, R=300)]
done = set()
if os.path.exists(out):
    done = {json.loads(l)["key"] for l in open(out)}
splits = {}
for vs in (0, 1):
    Xtr_raw, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=vs)
    Xf, Xv, yf, yv = train_test_split(Xtr_raw, ytr, test_size=0.2, stratify=ytr, random_state=vs)
    pp = L.Preprocessor(cat, "quantile")
    splits[vs] = (B.to_grid(pp.fit_transform(Xf)), yf, B.to_grid(pp.transform(Xv)), yv)
del X
for cfg in CFG:
    key = json.dumps(cfg, sort_keys=True)
    if key in done: continue
    res = {}
    for vs, (Uf, yf, Uv, yv) in splits.items():
        t = time.time()
        p = dict(objective="multi:softprob", num_class=C, eta=cfg["eta"], tree_method="hist", max_bin=256, subsample=0.8,
                 colsample_bytree=cfg["cs"], reg_lambda=cfg["lam"], nthread=2, seed=vs, grow_policy=cfg["gp"])
        if cfg["gp"] == "lossguide": p.update(max_depth=0, max_leaves=cfg["leaves"])
        else: p["max_depth"] = cfg["depth"]
        w = B.class_weights(yf, C, cfg["beta"]) if cfg["beta"] else None
        bst = xgb.train(p, xgb.DMatrix(Uf, label=yf, weight=w), cfg["R"])
        dv = xgb.DMatrix(Uv)
        for r in (50, 100, 200, 300, 400, 600):
            if r > cfg["R"]: continue
            pv = bst.predict(dv, iteration_range=(0, r)).argmax(1)
            d = bst[:r].get_dump(dump_format="json")
            kb = (5 + 4 * C + sum(6 for _ in d) + sum(t_.count('"split"') for t_ in d) * 4 + sum(t_.count('"leaf"') for t_ in d) * 2) / 1024
            res.setdefault(r, {})[vs] = dict(acc=float(accuracy_score(yv, pv)), mf1=float(f1_score(yv, pv, average="macro")), kb=kb)
        print(ds, cfg, "split", vs, round(time.time() - t), "s", flush=True)
    for r, v in res.items():
        rec = dict(key=key, cfg=cfg, r=r, acc=np.mean([v[s]["acc"] for s in v]), acc_s=[v[s]["acc"] for s in v],
                   mf1=np.mean([v[s]["mf1"] for s in v]), kb=np.mean([v[s]["kb"] for s in v]))
        open(out, "a").write(json.dumps(rec) + "\n")
        print(json.dumps({k: rec[k] for k in ("r", "acc", "mf1", "kb")}), flush=True)
