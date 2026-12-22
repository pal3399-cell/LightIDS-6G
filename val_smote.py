"""Budget selection for the SMOTE condition: SMOTE on the fitting part only, validation on original (non-oversampled) flows, two splits.
Class weights are not used (beta = 0) because the training set is balanced. Usage: python3 val_smote.py <out.jsonl>"""
import os
import sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from imblearn.over_sampling import SMOTE
import lightids as L, boost as B
from datasets import LOADERS
X, y, N, cat = LOADERS["nslkdd"]("data/nslkdd"); C = len(N)
sp = {}
for vs in (0, 1):
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=vs)
    Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=vs)
    pp = L.Preprocessor(cat, "quantile"); A = pp.fit_transform(Xf); V = pp.transform(Xv)
    A, yf = SMOTE(random_state=vs).fit_resample(A, yf)
    sp[vs] = (B.to_grid(A), yf, B.to_grid(V), yv)
out = open(sys.argv[1], "a")
DONE = {(json.loads(l)["depth"], json.loads(l)["eta"]) for l in open(sys.argv[1])} if __import__("os").path.exists(sys.argv[1]) else set()
for d, eta, R in ((4, 0.3, 300), (6, 0.3, 300), (8, 0.3, 300), (6, 0.1, 600), (8, 0.1, 600)):
    if (d, eta) in DONE: continue
    res = {}
    for vs, (U, yf, V, yv) in sp.items():
        bst = B.train(U, yf, C, vs, depth=d, eta=eta, rounds=R, beta=0.0); dv = xgb.DMatrix(V)
        for r in (50, 100, 200, 300, 400, 600):
            if r > R: continue
            pv = bst.predict(dv, iteration_range=(0, r)).argmax(1); dm = bst[:r].get_dump(dump_format="json")
            kb = (5 + 4 * C + 6 * len(dm) + sum(t.count('"split"') for t in dm) * 4 + sum(t.count('"leaf"') for t in dm) * 2) / 1024
            res.setdefault(r, []).append((accuracy_score(yv, pv), f1_score(yv, pv, average="macro"), kb))
    for r, v in res.items():
        rec = dict(depth=d, eta=eta, r=r, acc=float(np.mean([a for a, _, _ in v])), mf1=float(np.mean([m for _, m, _ in v])), kb=float(np.mean([k for _, _, k in v])))
        out.write(json.dumps(rec) + "\n"); out.flush(); print(rec, flush=True)
