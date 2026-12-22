"""Stage A of the validation-based tuning: preprocessing (scaling, SMOTE) and number of features d'.
Uses only the training partition of seed 0, split again into fit (80%) and validation (20%).
Usage: python3 -I tune_a.py <dataset> <data_dir> <out_json> <scaling> <smote:0|1> <dprime>"""
import os
import sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import lightids as L
from datasets import LOADERS

ds, ddir, out, scaling, smote, dprime = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
SEED = 0
t0 = time.time()
X, y, names, cat = LOADERS[ds](ddir)
C = len(names)
Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)       # test partition is never touched
Xfit, Xval, yfit, yval = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=SEED + 1000)
pp = L.Preprocessor(cat, scaling)
A, V = pp.fit_transform(Xfit), pp.transform(Xval)
cat_idx = [list(X.columns).index(c) for c in cat]
feats, mi = L.select_features(A, yfit, dprime, cat_idx)
A, V = A[:, feats], V[:, feats]
if smote:
    A, yfit = SMOTE(random_state=SEED).fit_resample(A, yfit)
ens = L.train_ensemble(A, yfit, C, SEED)
R = dict(scaling=scaling, smote=smote, dprime=dprime, feats=feats, val_acc_fs=float((ens.predict(V) == yval).mean()), size_fs=ens.size_bytes())
pq = L.quantize(L.prune(ens, 1e-4), 8)
R.update(val_acc_pq=float((pq.predict(V) == yval).mean()), size_pq=pq.size_bytes(), time=time.time() - t0)
json.dump(R, open(out, "w"))
print(R["scaling"], R["smote"], R["dprime"], round(R["val_acc_fs"] * 100, 2), round(R["val_acc_pq"] * 100, 2), R["size_fs"], R["size_pq"], round(R["time"]), flush=True)
