"""Validation-based tuning of the strongest reference methods with the same protocol as the proposed model
(seed-0 split of the training partition into fitting (80%) and validation (20%) parts; best validation accuracy is selected).
Usage: python3 tune_baselines.py <dataset> <data_dir> <out.jsonl>   (resumable)"""
import sys, json, os, time, gc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb, lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier
import lightids as L
from datasets import LOADERS

ds, ddir, out = sys.argv[1:4]
X, y, N, cat = LOADERS[ds](ddir); C = len(N)
Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=0)
del X, Xtr; gc.collect()
pp = L.Preprocessor(cat, "quantile"); A, V = pp.fit_transform(Xf), pp.transform(Xv)
done = {json.loads(l)["key"] for l in open(out)} if os.path.exists(out) else set()


def rec(key, cfg, r, pred, t):
    open(out, "a").write(json.dumps(dict(key=key, cfg=cfg, r=r, acc=float(accuracy_score(yv, pred)), mf1=float(f1_score(yv, pred, average="macro")), s=round(t))) + "\n")


big = len(yf) > 200000
XG = [dict(m="XGBoost", depth=d, eta=e) for d in (4, 6, 8, 10) for e in (0.1, 0.3)]
LG = [dict(m="LightGBM", leaves=nl, lr=lr) for nl in (15, 31, 63, 127) for lr in (0.05, 0.1)]
RFG = [dict(m="RF", mf=mf, leaf=ml) for mf in ("sqrt", 0.3, 0.5) for ml in (1, 2)]
dv = xgb.DMatrix(V)
for cfg in XG + LG + RFG:
    key = json.dumps(cfg, sort_keys=True)
    if key in done: continue
    t = time.time()
    if cfg["m"] == "XGBoost":
        p = dict(objective="multi:softprob", num_class=C, max_depth=cfg["depth"], eta=cfg["eta"], tree_method="hist", subsample=0.8, colsample_bytree=0.8, nthread=2, seed=0)
        R = 400 if big else 800
        bst = xgb.train(p, xgb.DMatrix(A, label=yf), R)
        for r in (100, 200, 400, 800):
            if r <= R: rec(key, cfg, r, bst.predict(dv, iteration_range=(0, r)).argmax(1), time.time() - t)
    elif cfg["m"] == "LightGBM":
        R = 400 if big else 800
        g = lgb.LGBMClassifier(n_estimators=R, learning_rate=cfg["lr"], num_leaves=cfg["leaves"], subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                               max_delta_step=1.0, n_jobs=2, verbose=-1, random_state=0).fit(A, yf)
        for r in (100, 200, 400, 800):
            if r <= R: rec(key, cfg, r, g.predict(V, num_iteration=r), time.time() - t)
    else:
        rf = RandomForestClassifier(200, max_features=cfg["mf"], min_samples_leaf=cfg["leaf"], n_jobs=2, random_state=0).fit(A, yf)
        P = np.zeros((len(yv), C))
        for k, e in enumerate(rf.estimators_):
            pr = e.predict_proba(V); P[:, rf.classes_] += pr
            if k + 1 in (100, 200): rec(key, cfg, k + 1, P.argmax(1), time.time() - t)
        del rf; gc.collect()
    print(ds, cfg, round(time.time() - t), "s", flush=True)
