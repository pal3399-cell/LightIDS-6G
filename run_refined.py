"""LightIDS-6G-S with global leaf refinement (scalar leaves, int8 storage, same structure and size) on the NSL-KDD conditions.
cond: random (main 80/20 split) | official (KDDTrain+/KDDTest+) | smote (SMOTE-tuned S budget). Usage: python3 run_refined.py <cond> <seed>"""
import os
import sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
import lightids as L, boost as B, refine as RF
from datasets import LOADERS
cond, SEED = sys.argv[1], int(sys.argv[2])
S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings_v2_nslkdd.json")))
X, y, N, cat = LOADERS["nslkdd"]("data/nslkdd"); C = 5
if cond == "official":
    n = 125973; Xtr, Xte, ytr, yte = X.iloc[:n], X.iloc[n:], y[:n], y[n:]
else:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
pp = L.Preprocessor(cat, "quantile"); A = pp.fit_transform(Xtr); T = pp.transform(Xte)
hp = dict(depth=S["depth"], eta=S["eta"], rounds=S["rounds"], beta=S["beta"])
if cond == "smote":
    from imblearn.over_sampling import SMOTE
    A, ytr = SMOTE(random_state=SEED).fit_resample(A, ytr)
    V = [json.loads(l) for l in open("runs/cond/val_smote.jsonl")]; best = max(V, key=lambda r: r["acc"])
    r = min([v for v in V if v["acc"] >= best["acc"] - 0.0005], key=lambda v: v["kb"]); hp = dict(depth=r["depth"], eta=r["eta"], rounds=r["r"], beta=0.0)
U, Ut = B.to_grid(A), B.to_grid(T)
bst = B.train(U, ytr, C, SEED, **hp); size = B.Compact(bst, C, Xref=U).size_bytes()
w = B.class_weights(ytr, C, hp["beta"]) if hp["beta"] else None
pred, _ = RF.refine(bst, U, ytr, C, w=w, lam=10.0, mode="scalar", seed=SEED); p = pred(Ut).argmax(1)
_, rc, fc, _ = precision_recall_fscore_support(yte, p, labels=range(C), zero_division=0)
rec = dict(acc=float(accuracy_score(yte, p)), mf1=float(f1_score(yte, p, average="macro")), f1=float(f1_score(yte, p, average="weighted")), rec_c=rc.tolist(), f1_c=fc.tolist(),
           attack_detect=float((p[yte != 0] != 0).mean()), normal_fpr=float((p[yte == 0] != 0).mean()), bytes=size, hp=hp)
f = f"runs/v2/nslkdd_s{SEED}.json" if cond == "random" else f"runs/cond/nslkdd_{cond}_s{SEED}.json"
R = json.load(open(f)); name = "v2+GR" if cond != "smote" else "v2 (SMOTE-tuned)+GR"; R["m"][name] = rec; json.dump(R, open(f, "w"))
print(cond, SEED, name, round(rec["acc"], 5), round(rec["mf1"], 4), size / 1024, flush=True)
