"""Additional evaluation conditions on NSL-KDD (same methods, same fixed settings as the main runs; nothing tuned on the test data).
  official : train on KDDTrain+ (125,973 records), test on the official KDDTest+ file (22,544 records; contains attack types absent from training)
  smote    : pooled stratified 80/20 split as in the main runs, SMOTE applied to the training partition only (after preprocessing), for every method
Usage: python3 run_cond.py <official|smote> <seed> <out_dir>"""
import sys, json, os, time, gc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb, lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
import lightids as L, boost as B
from datasets import LOADERS

cond, SEED, odir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
os.makedirs(odir, exist_ok=True)
OUT = f"{odir}/nslkdd_{cond}_s{SEED}.json"
S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings_v2_nslkdd.json")))
X, y, NAMES, cat = LOADERS["nslkdd"]("data/nslkdd"); C = len(NAMES)
if cond == "official":
    n_tr = 125973
    Xtr_raw, Xte_raw, ytr, yte = X.iloc[:n_tr], X.iloc[n_tr:], y[:n_tr], y[n_tr:]
else:
    Xtr_raw, Xte_raw, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
pp = L.Preprocessor(cat, "quantile")
Xtr, Xte = pp.fit_transform(Xtr_raw), pp.transform(Xte_raw)
if cond == "smote":
    from imblearn.over_sampling import SMOTE
    Xtr, ytr = SMOTE(random_state=SEED).fit_resample(Xtr, ytr)
Utr, Ute = B.to_grid(Xtr), B.to_grid(Xte)
R = json.load(open(OUT)) if os.path.exists(OUT) else dict(cond=cond, seed=SEED, n_train=int(len(ytr)), n_test=int(len(yte)), test_counts=np.bincount(yte, minlength=C).tolist(), m={})
t0 = time.time()


def put(name, pred, **kw):
    pr, rc, fc, _ = precision_recall_fscore_support(yte, pred, labels=range(C), zero_division=0)
    R["m"][name] = dict(acc=float(accuracy_score(yte, pred)), mf1=float(f1_score(yte, pred, average="macro", labels=range(C), zero_division=0)),
                        f1=float(f1_score(yte, pred, average="weighted", zero_division=0)), rec_c=rc.tolist(), f1_c=fc.tolist(),
                        attack_detect=float((pred[yte != 0] != 0).mean()), normal_fpr=float((pred[yte == 0] != 0).mean()), **kw)
    json.dump(R, open(OUT, "w"))
    print(cond, SEED, name, round(R["m"][name]["acc"], 5), round(R["m"][name]["mf1"], 4), round(time.time() - t0), flush=True)


for name, hp in (("v2", dict(depth=S["depth"], eta=S["eta"], rounds=S["rounds"], beta=S["beta"])),
                 ("v2-A", dict(depth=S["A"]["depth"], eta=S["A"]["eta"], rounds=S["A"]["rounds"], beta=S["A"]["beta"]))):
    if name in R["m"]: continue
    bst = B.train(Utr, ytr, C, SEED, **hp); m = B.Compact(bst, C, Xref=Utr)
    put(name, m.predict(Ute), bytes=m.size_bytes())
if "XGBoost" not in R["m"]:
    p = dict(objective="multi:softprob", num_class=C, max_depth=8, eta=0.1, tree_method="hist", subsample=0.8, colsample_bytree=0.8, nthread=2, seed=SEED)
    put("XGBoost", xgb.train(p, xgb.DMatrix(Xtr, label=ytr), 400).predict(xgb.DMatrix(Xte)).argmax(1))
if "LightGBM" not in R["m"]:
    g = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, max_delta_step=1.0,
                           n_jobs=2, verbose=-1, random_state=SEED).fit(Xtr, ytr)
    put("LightGBM", g.predict(Xte))
if "RF" not in R["m"]:
    put("RF", RandomForestClassifier(100, n_jobs=2, random_state=SEED).fit(Xtr, ytr).predict(Xte)); gc.collect()
if "ExtraTrees" not in R["m"]:
    put("ExtraTrees", ExtraTreesClassifier(100, n_jobs=2, random_state=SEED).fit(Xtr, ytr).predict(Xte)); gc.collect()
if "MLP" not in R["m"]:
    put("MLP", MLPClassifier((256, 128), early_stopping=True, max_iter=100, random_state=SEED).fit(Xtr, ytr).predict(Xte))
