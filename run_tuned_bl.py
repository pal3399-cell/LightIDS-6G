"""Final runs of the validation-tuned XGBoost, LightGBM and Random Forest (keys XGBoost-T, LightGBM-T, RF-T) on the test partitions.
cond: random (main split of <dataset>) | official | smote (NSL-KDD; settings tuned on the NSL-KDD validation split)
Usage: python3 run_tuned_bl.py <dataset> <cond> <seed>"""
import os
import sys, json, time, gc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb, lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.ensemble import RandomForestClassifier
import lightids as L, boost as B
from datasets import LOADERS

ds, cond, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3])
T = [json.loads(l) for l in open(f"runs/v2/tune_bl_{ds}.jsonl")]
best = {m: max([r for r in T if r["cfg"]["m"] == m], key=lambda r: r["acc"]) for m in ("XGBoost", "LightGBM", "RF")}
X, y, N, cat = LOADERS[ds](f"data/{ds}"); C = len(N)
if cond == "official":
    n = 125973; Xtr, Xte, ytr, yte = X.iloc[:n], X.iloc[n:], y[:n], y[n:]
else:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
del X; gc.collect()
pp = L.Preprocessor(cat, "quantile"); A, Te = pp.fit_transform(Xtr), pp.transform(Xte)
if cond == "smote":
    from imblearn.over_sampling import SMOTE
    A, ytr = SMOTE(random_state=SEED).fit_resample(A, ytr)
f = f"runs/v2/{ds}_s{SEED}.json" if cond == "random" else f"runs/cond/{ds}_{cond}_s{SEED}.json"
R = json.load(open(f))


def put(name, pred, size, cfg, r):
    _, rc, fc, _ = precision_recall_fscore_support(yte, pred, labels=range(C), zero_division=0)
    R["m"][name] = dict(acc=float(accuracy_score(yte, pred)), mf1=float(f1_score(yte, pred, average="macro", labels=range(C), zero_division=0)),
                        f1=float(f1_score(yte, pred, average="weighted", zero_division=0)), rec_c=rc.tolist(), f1_c=fc.tolist(), bytes=int(size),
                        attack_detect=float((pred[yte != 0] != 0).mean()), normal_fpr=float((pred[yte == 0] != 0).mean()), tuned=dict(cfg=cfg, r=r))
    json.dump(R, open(f, "w")); print(ds, cond, SEED, name, round(R["m"][name]["acc"], 5), round(size / 1024, 1), flush=True)


t0 = time.time()
c, r = best["XGBoost"]["cfg"], best["XGBoost"]["r"]
p = dict(objective="multi:softprob", num_class=C, max_depth=c["depth"], eta=c["eta"], tree_method="hist", subsample=0.8, colsample_bytree=0.8, nthread=2, seed=SEED)
bst = xgb.train(p, xgb.DMatrix(A, label=ytr), r)
put("XGBoost-T", bst.predict(xgb.DMatrix(Te)).argmax(1), B.Compact(bst, C, grid=False, leaf_bits=None, Xref=A.astype(np.float32)).size_bytes(), c, r)
del bst; gc.collect()
c, r = best["LightGBM"]["cfg"], best["LightGBM"]["r"]
g = lgb.LGBMClassifier(n_estimators=r, learning_rate=c["lr"], num_leaves=c["leaves"], subsample=0.8, subsample_freq=1, colsample_bytree=0.8, max_delta_step=1.0,
                       n_jobs=2, verbose=-1, random_state=SEED).fit(A, ytr)
dm = g.booster_.dump_model()["tree_info"]; nl = sum(ti["num_leaves"] for ti in dm)
put("LightGBM-T", g.predict(Te), 6 + 4 * C + len(dm) * 6 + (nl - len(dm)) * 7 + nl * 5, c, r)
del g; gc.collect()
c, r = best["RF"]["cfg"], best["RF"]["r"]
rf = RandomForestClassifier(r, max_features=c["mf"], min_samples_leaf=c["leaf"], n_jobs=2, random_state=SEED).fit(A, ytr)
nodes = sum(e.tree_.node_count for e in rf.estimators_); leaves = sum((e.tree_.children_left == -1).sum() for e in rf.estimators_)
put("RF-T", rf.predict(Te), 6 + r * 6 + (nodes - leaves) * 7 + leaves * (1 + C), c, r)
print("done", round(time.time() - t0), "s", flush=True)
