"""Leave-one-category-out for v2: train without attack category c, report the share of category-c test flows flagged as non-normal.
Usage: python3 loco_v2.py <dataset> <data_dir> <settings_v2.json> <out_dir> <seed>"""
import sys, json, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import train_test_split
import lightids as L, boost as B
from datasets import LOADERS

ds, ddir, sfile, odir, SEED = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
S = json.load(open(sfile))
X, y, NAMES, cat = LOADERS[ds](ddir)
C = len(NAMES)
Xtr_raw, Xte_raw, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
pp = L.Preprocessor(cat, "quantile")
Utr, Ute = B.to_grid(pp.fit_transform(Xtr_raw)), B.to_grid(pp.transform(Xte_raw))
R = {}
for c in range(1, C):
    keep = ytr != c
    remap = np.array([i for i in range(C) if i != c])
    yk = np.searchsorted(remap, ytr[keep])
    bst = B.train(Utr[keep], yk, C - 1, SEED, depth=S["depth"], eta=S["eta"], rounds=S["rounds"], beta=S["beta"])
    m = B.Compact(bst, C - 1, Xref=Utr[keep])
    pred = remap[m.predict(Ute)]
    R[NAMES[c]] = dict(unseen_detect=float((pred[yte == c] != 0).mean()), n=int((yte == c).sum()), normal_fpr=float((pred[yte == 0] != 0).mean()))
    print(ds, SEED, NAMES[c], R[NAMES[c]], flush=True)
json.dump(R, open(f"{odir}/{ds}_loco_s{SEED}.json", "w"))
