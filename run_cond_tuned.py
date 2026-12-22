"""SMOTE condition: proposed model with budgets selected on the SMOTE validation search (val_smote.jsonl; rules S and A; beta = 0).
Usage: python3 run_cond_tuned.py <seed>"""
import os
import sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from imblearn.over_sampling import SMOTE
import lightids as L, boost as B
from datasets import LOADERS
SEED = int(sys.argv[1])
V = [json.loads(l) for l in open("runs/cond/val_smote.jsonl")]
best = max(V, key=lambda r: r["acc"]); Sr = min([r for r in V if r["acc"] >= best["acc"] - 0.0005], key=lambda r: r["kb"])
X, y, N, cat = LOADERS["nslkdd"]("data/nslkdd"); C = len(N)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
pp = L.Preprocessor(cat, "quantile"); A = pp.fit_transform(Xtr); T = pp.transform(Xte)
A, ytr = SMOTE(random_state=SEED).fit_resample(A, ytr); U, Ut = B.to_grid(A), B.to_grid(T)
f = f"runs/cond/nslkdd_smote_s{SEED}.json"; R = json.load(open(f))
for name, r in (("v2 (SMOTE-tuned)", Sr), ("v2-A (SMOTE-tuned)", best)):
    bst = B.train(U, ytr, C, SEED, depth=r["depth"], eta=r["eta"], rounds=r["r"], beta=0.0); m = B.Compact(bst, C, Xref=U); pred = m.predict(Ut)
    _, rc, fc, _ = precision_recall_fscore_support(yte, pred, labels=range(C), zero_division=0)
    R["m"][name] = dict(acc=float(accuracy_score(yte, pred)), mf1=float(f1_score(yte, pred, average="macro")), rec_c=rc.tolist(), f1_c=fc.tolist(),
                        attack_detect=float((pred[yte != 0] != 0).mean()), normal_fpr=float((pred[yte == 0] != 0).mean()), bytes=m.size_bytes(), budget=r)
    print(SEED, name, R["m"][name]["acc"], m.size_bytes() / 1024, flush=True)
json.dump(R, open(f, "w"))
