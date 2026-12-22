"""Rule-A configuration of the extended two-split search (val_grid2.py), added to the main result files as 'v2-A2'.
Usage: python3 run_A2.py <dataset> <data_dir> <seed>"""
import os
import sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
import lightids as L, boost as B
from datasets import LOADERS
ds, ddir, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3])
Rv = [json.loads(l) for l in open(f"runs/v2/val2_{ds}.jsonl")]
best = max(Rv, key=lambda r: r["acc"]); c = best["cfg"]
X, y, N, cat = LOADERS[ds](ddir); C = len(N)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
pp = L.Preprocessor(cat, "quantile"); Utr, Ute = B.to_grid(pp.fit_transform(Xtr)), B.to_grid(pp.transform(Xte))
hp = dict(eta=c["eta"], rounds=best["r"], beta=c["beta"], colsample=c["cs"], lam=c["lam"], grow=c["gp"])
hp.update(dict(leaves=c["leaves"]) if c["gp"] == "lossguide" else dict(depth=c["depth"]))
bst = B.train(Utr, ytr, C, SEED, **hp); m = B.Compact(bst, C, Xref=Utr); pred = m.predict(Ute)
assert (pred == bst.predict(xgb.DMatrix(Ute)).argmax(1)).mean() > 0.9999
f = f"runs/v2/{ds}_s{SEED}.json"; R = json.load(open(f))
_, rc, fc, _ = precision_recall_fscore_support(yte, pred, labels=range(C), zero_division=0)
R["m"]["v2-A2"] = dict(acc=float(accuracy_score(yte, pred)), mf1=float(f1_score(yte, pred, average="macro", labels=range(C), zero_division=0)),
                       f1=float(f1_score(yte, pred, average="weighted")), rec_c=rc.tolist(), f1_c=fc.tolist(), bytes=m.size_bytes(), hp=hp, val=best)
json.dump(R, open(f, "w")); print(ds, SEED, "v2-A2", R["m"]["v2-A2"]["acc"], R["m"]["v2-A2"]["bytes"] / 1024, flush=True)
