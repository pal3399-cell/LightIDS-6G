"""Stages B and C of the validation-based tuning (seed 0, fit/validation split of the training partition only).
Stage B: pruning threshold tau x bit width b. Rule: smallest serialized model whose validation accuracy is
         at least (validation accuracy of the uncompressed FS model) - 0.5 percentage points.
Stage C: distillation weight alpha x temperature T on top of the stage-B model. Rule: highest validation accuracy
         (ties -> larger alpha).
Usage: python3 -I tune_bc.py <dataset> <data_dir> <out_json> <scaling> <smote:0|1> <dprime>"""
import os
import sys, json, time, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import lightids as L
from datasets import LOADERS

ds, ddir, out, scaling, smote, dprime = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
SEED, TOL = 0, 0.005
t0 = time.time()
X, y, names, cat = LOADERS[ds](ddir)
C = len(names)
Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
Xfit, Xval, yfit, yval = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=SEED + 1000)
pp = L.Preprocessor(cat, scaling)
A, V = pp.fit_transform(Xfit), pp.transform(Xval)
feats, _ = L.select_features(A, yfit, dprime, [list(X.columns).index(c) for c in cat])
A, V = A[:, feats], V[:, feats]
if smote:
    A, yfit = SMOTE(random_state=SEED).fit_resample(A, yfit)
ens = L.train_ensemble(A, yfit, C, SEED)
acc = lambda m: float((m.predict(V) == yval).mean())
ref = acc(ens)
R = dict(ref_val_acc=ref, ref_size=ens.size_bytes(), grid_b=[], grid_c=[])
best = None
for tau, bits in itertools.product([0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3], [6, 8, 10, 12, 16]):
    m = L.quantize(L.prune(ens, tau) if tau else ens, bits)
    r = dict(tau=tau, bits=bits, val_acc=acc(m), size=m.size_bytes(), nodes=m.n_nodes())
    R["grid_b"].append(r)
    print("B", r, flush=True)
    if r["val_acc"] >= ref - TOL and (best is None or r["size"] < best["size"]):
        best = r
R["chosen_b"] = best
pq = L.quantize(L.prune(ens, best["tau"]) if best["tau"] else ens, best["bits"])
tch = L.train_teacher(A, yfit, C, SEED)
pT = L.teacher_proba(tch, A, C)
R["teacher_val_acc"] = float((L.teacher_proba(tch, V, C).argmax(1) == yval).mean())
bc = None
for alpha, T in itertools.product([1.0, 0.9, 0.7, 0.5, 0.3], [1, 3, 5]):
    if alpha == 1.0 and T != 1:
        continue
    m = L.distill(pq, A, yfit, pT, alpha, T)
    r = dict(alpha=alpha, T=T, val_acc=acc(m), size=m.size_bytes())
    R["grid_c"].append(r)
    print("C", r, flush=True)
    if bc is None or r["val_acc"] > bc["val_acc"] + 1e-12:
        bc = r
R["chosen_c"] = bc
R["time"] = time.time() - t0
json.dump(R, open(out, "w"), indent=1)
print("chosen", best, bc, round(R["time"]), flush=True)
