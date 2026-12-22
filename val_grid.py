import os
import sys, json, time, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import lightids as L
from datasets import LOADERS
ds, ddir = sys.argv[1], sys.argv[2]
X, y, NAMES, cat = LOADERS[ds](ddir); C = len(NAMES)
Xtr_raw, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
Xf_raw, Xv_raw, yf, yv = train_test_split(Xtr_raw, ytr, test_size=0.2, stratify=ytr, random_state=0)
pp = L.Preprocessor(cat, "quantile"); Xf, Xv = pp.fit_transform(Xf_raw), pp.transform(Xv_raw)
Qf, Qv = np.round(Xf * 255), np.round(Xv * 255)
df, dv = xgb.DMatrix(Qf, label=yf), xgb.DMatrix(Qv)
cnt = np.bincount(yf, minlength=C)
GRID = ([4, 6, 8], [0.3], [0, 0.25], [0.8]) if len(sys.argv) < 4 else json.loads(sys.argv[3])
for depth, eta, cw, ss in itertools.product(*GRID):
    w = ((cnt.max() / cnt) ** cw)[yf]; df.set_weight(w)
    p = dict(objective="multi:softprob", num_class=C, max_depth=depth, eta=eta, tree_method="hist", max_bin=256, subsample=ss, colsample_bytree=0.8, nthread=2, seed=0)
    bst = xgb.train(p, df, 300)
    for r in (50, 100, 200, 300, 600):
        if r > bst.num_boosted_rounds(): continue
        pv = bst.predict(dv, iteration_range=(0, r)).argmax(1)
        d = bst[:r].get_dump(dump_format="json")
        kb = (8 + sum(t.count('"split"') for t in d) * 4 + sum(t.count('"leaf"') for t in d) * 2) / 1024
        print(json.dumps(dict(d=depth, eta=eta, cw=cw, r=r, acc=round(accuracy_score(yv, pv), 5), mf1=round(f1_score(yv, pv, average="macro"), 4), kb=round(kb, 1))), flush=True)
