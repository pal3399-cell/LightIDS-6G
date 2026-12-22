"""Official split: models selected by the novelty-aware validation (val_novel.jsonl, KDDTrain+ only), evaluated once on KDDTest+.
v2-R: best proposed configuration; XGBoost-R: best XGBoost configuration of the same search. Usage: python3 run_official_R.py <seed>"""
import os
import sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
import lightids as L, boost as B
from datasets import LOADERS
SEED = int(sys.argv[1])
V = [json.loads(l) for l in open("runs/cond/val_novel.jsonl")]
bv = max([r for r in V if r["cfg"]["m"] == "v2"], key=lambda r: r["acc"]); bx = max([r for r in V if r["cfg"]["m"] == "xgb"], key=lambda r: r["acc"])
X, y, N, cat = LOADERS["nslkdd"]("data/nslkdd"); C = 5; n = 125973
pp = L.Preprocessor(cat, "quantile"); A = pp.fit_transform(X.iloc[:n]); T = pp.transform(X.iloc[n:]); ytr, yte = y[:n], y[n:]
f = f"runs/cond/nslkdd_official_s{SEED}.json"; R = json.load(open(f))
def put(name, pred, **kw):
    _, rc, fc, _ = precision_recall_fscore_support(yte, pred, labels=range(C), zero_division=0)
    R["m"][name] = dict(acc=float(accuracy_score(yte, pred)), mf1=float(f1_score(yte, pred, average="macro")), f1=float(f1_score(yte, pred, average="weighted")),
                        rec_c=rc.tolist(), f1_c=fc.tolist(), attack_detect=float((pred[yte != 0] != 0).mean()), normal_fpr=float((pred[yte == 0] != 0).mean()), **kw)
    print(SEED, name, round(R["m"][name]["acc"], 5), round(R["m"][name]["mf1"], 4), flush=True)
c = bv["cfg"]; lv = 2 ** c["bits"] - 1
U, Ut = np.round(A * lv).astype(np.float32), np.round(np.clip(T, 0, 1) * lv).astype(np.float32)
bst = B.train(U, ytr, C, SEED, depth=c["depth"], eta=c["eta"], rounds=bv["r"], beta=c["beta"]); m = B.Compact(bst, C, Xref=U)
put("v2-R", m.predict(Ut), bytes=m.size_bytes(), cfg=c, r=bv["r"])
c = bx["cfg"]; p = dict(objective="multi:softprob", num_class=C, max_depth=c["depth"], eta=c["eta"], tree_method="hist", subsample=0.8, colsample_bytree=0.8, nthread=2, seed=SEED)
bst = xgb.train(p, xgb.DMatrix(A, label=ytr), bx["r"]); mx = B.Compact(bst, C, grid=False, leaf_bits=None, Xref=A.astype(np.float32))
put("XGBoost-R", bst.predict(xgb.DMatrix(T)).argmax(1), bytes=mx.size_bytes(), cfg=c, r=bx["r"])
json.dump(R, open(f, "w"))
