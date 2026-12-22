"""Novelty-aware validation on KDDTrain+ only (the official test file is never used).
Within each attack category, a random ~1/3 of the attack TYPES is held out entirely; validation = held-out types + 20% of the rest
(incl. normal). This mimics the official KDDTest+ file, which contains types absent from training.
Candidates: proposed model with input grids of 4-8 bits, depths 3-6, class weights; XGBoost (float) with depths 4-8 (tuned the same way, for fairness).
Usage: python3 val_novel.py <out.jsonl>"""
import sys, json, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import lightids as L, boost as B
from datasets import NSL_CAT

cols = [f"f{i}" for i in range(41)] + ["label", "difficulty"]
df = pd.read_csv("data/nslkdd/KDDTrain+.txt", header=None, names=cols)
X, typ = df[cols[:41]], df["label"].values; y = pd.Series(typ).map(NSL_CAT).astype(int).values; C = 5
out = sys.argv[1]
done = {json.loads(l)["key"] for l in open(out)} if os.path.exists(out) else set()
parts = []
for ps in range(4):
    rng = np.random.RandomState(ps); hold = []
    for c in range(1, C):
        ts = sorted(t for t in set(typ[y == c]) if (typ == t).sum() < 5000); rng.shuffle(ts)
        if len(ts) >= 2: hold += ts[: max(1, len(ts) // 3)]
    novel = np.isin(typ, hold)
    rest = np.where(~novel)[0]
    fit_i, val_i = train_test_split(rest, test_size=0.2, stratify=y[rest], random_state=ps)
    val_i = np.concatenate([val_i, np.where(novel)[0]])
    pp = L.Preprocessor(["f1", "f2", "f3"], "quantile"); A = pp.fit_transform(X.iloc[fit_i]); V = pp.transform(X.iloc[val_i])
    parts.append((A, y[fit_i], V, y[val_i], hold, novel[val_i]))
    print("partition", ps, "held-out types", hold, "val", len(val_i), "novel", int(novel.sum()), flush=True)
CANDS = [dict(m="v2", bits=b, depth=d, beta=be, eta=0.3, R=200) for b in (8, 6, 5, 4) for d in (3, 4, 6) for be in (0.0, 0.25)]
CANDS += [dict(m="xgb", depth=d, eta=0.1, R=400) for d in (4, 6, 8)]
for cf in CANDS:
    key = json.dumps(cf, sort_keys=True)
    if key in done: continue
    res = {}
    for ps, (A, yf, V, yv, hold, nov) in enumerate(parts):
        if cf["m"] == "v2":
            lv = 2 ** cf["bits"] - 1
            Uf, Uv = np.round(A * lv).astype(np.float32), np.round(np.clip(V, 0, 1) * lv).astype(np.float32)
            bst = B.train(Uf, yf, C, ps, depth=cf["depth"], eta=cf["eta"], rounds=cf["R"], beta=cf["beta"]); dv = xgb.DMatrix(Uv)
        else:
            p = dict(objective="multi:softprob", num_class=C, max_depth=cf["depth"], eta=cf["eta"], tree_method="hist", subsample=0.8, colsample_bytree=0.8, nthread=2, seed=ps)
            bst = xgb.train(p, xgb.DMatrix(A, label=yf), cf["R"]); dv = xgb.DMatrix(V)
        for r in (50, 100, 200, 400):
            if r > cf["R"]: continue
            pr = bst.predict(dv, iteration_range=(0, r)).argmax(1)
            res.setdefault(r, []).append(dict(acc=accuracy_score(yv, pr), mf1=f1_score(yv, pr, average="macro"), novel_det=float((pr[nov] != 0).mean())))
    for r, v in res.items():
        rec = dict(key=key, cfg=cf, r=r, acc=float(np.mean([x["acc"] for x in v])), acc_p=[x["acc"] for x in v], mf1=float(np.mean([x["mf1"] for x in v])),
                   novel_det=float(np.mean([x["novel_det"] for x in v])))
        open(out, "a").write(json.dumps(rec) + "\n")
    print(cf, {r: round(100 * np.mean([x["acc"] for x in v]), 2) for r, v in res.items()}, flush=True)
