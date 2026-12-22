"""Validation-split exploration (seed 0): baselines' ceiling and soft-label distillation into a boosted student."""
import os
import sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb, lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
import lightids as L
from datasets import LOADERS

ds, ddir = sys.argv[1], sys.argv[2]
X, y, NAMES, cat = LOADERS[ds](ddir)
C = len(NAMES)
Xtr_raw, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
Xf_raw, Xv_raw, yf, yv = train_test_split(Xtr_raw, ytr, test_size=0.2, stratify=ytr, random_state=0)
pp = L.Preprocessor(cat, "quantile")
Xf, Xv = pp.fit_transform(Xf_raw), pp.transform(Xv_raw)
Qf, Qv = np.round(Xf * 255), np.round(Xv * 255)


def rep(name, pv, extra=None):
    r = dict(m=name, acc=round(accuracy_score(yv, pv), 5), mf1=round(f1_score(yv, pv, average="macro"), 5))
    r.update(extra or {}); print(json.dumps(r), flush=True)


def size_of(bst):
    d = bst.get_dump(dump_format="json")
    return round((8 + sum(t.count('"split"') for t in d) * 4 + sum(t.count('"leaf"') for t in d) * 2) / 1024, 1)


# ---- ceilings (full-size models on unquantized features)
rf = RandomForestClassifier(300, n_jobs=2, random_state=0).fit(Xf, yf); prf = rf.predict_proba(Xf); rep("RF300", rf.predict(Xv))
oob_rf = None
et = ExtraTreesClassifier(300, n_jobs=2, random_state=0).fit(Xf, yf); rep("ET300", et.predict(Xv)); del et
pX = dict(objective="multi:softprob", num_class=C, max_depth=8, eta=0.1, tree_method="hist", subsample=0.8, colsample_bytree=0.8, nthread=2, seed=0)
bx = xgb.train(pX, xgb.DMatrix(Xf, label=yf), 400); rep("XGB400", bx.predict(xgb.DMatrix(Xv)).argmax(1))
lg = lgb.LGBMClassifier(n_estimators=400, num_leaves=63, learning_rate=0.1, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=2, verbose=-1, random_state=0).fit(Xf, yf)
rep("LGBM400", lg.predict(Xv))

# ---- teacher soft labels on the fit partition must be out-of-sample: 5-fold cross-fitted teacher (RF + XGB average)
from sklearn.model_selection import StratifiedKFold
P = np.zeros((len(yf), C))
for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(Xf, yf)):
    r = RandomForestClassifier(200, n_jobs=2, random_state=k).fit(Xf[a], yf[a])
    pr = np.zeros((len(b), C)); pr[:, r.classes_] = r.predict_proba(Xf[b])
    g = xgb.train(pX, xgb.DMatrix(Xf[a], label=yf[a]), 300); pg = g.predict(xgb.DMatrix(Xf[b]))
    P[b] = 0.5 * pr + 0.5 * pg
print("teacher cross-fit acc on fit", accuracy_score(yf, P.argmax(1)), flush=True)
np.save("runs/kd_P.npy", P)


def softobj(Q):
    def f(pred, dtrain):
        pr = pred.reshape(len(Q), C); pr = np.exp(pr - pr.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
        w = dtrain.get_weight(); w = np.ones(len(Q)) if len(w) == 0 else w
        g = (pr - Q) * w[:, None]; h = np.maximum(2 * pr * (1 - pr), 1e-6) * w[:, None]
        return g.reshape(-1), h.reshape(-1)
    return f


def student(depth, rounds, alpha, cw=0.0, eta=0.3, gamma=0.0):
    Q = alpha * np.eye(C)[yf] + (1 - alpha) * P
    w = None
    if cw:
        cnt = np.bincount(yf, minlength=C); w = ((cnt.max() / cnt) ** cw)[yf]
    p = dict(num_class=C, max_depth=depth, eta=eta, tree_method="hist", max_bin=256, subsample=0.8, colsample_bytree=0.8,
             nthread=2, seed=0, gamma=gamma, disable_default_eval_metric=1)
    if alpha == 1.0:
        p["objective"] = "multi:softprob"; bst = xgb.train(p, xgb.DMatrix(Qf, label=yf, weight=w), rounds)
        pv = bst.predict(xgb.DMatrix(Qv)).argmax(1)
    else:
        p["objective"] = "multi:softprob"
        bst = xgb.train(p, xgb.DMatrix(Qf, label=yf, weight=w), rounds, obj=softobj(Q))
        pv = bst.predict(xgb.DMatrix(Qv), output_margin=True).reshape(len(yv), C).argmax(1)
    rep(f"S d{depth} r{rounds} a{alpha} cw{cw} g{gamma}", pv, dict(kb=size_of(bst)))


for cfg in [(4, 100, 1.0), (4, 100, 0.5), (4, 100, 0.0), (4, 100, 0.5, 0.5), (6, 50, 0.5), (6, 50, 0.5, 0.5), (4, 200, 0.5, 0.5), (3, 150, 0.5, 0.5), (4, 100, 0.5, 0.5, 0.3, 0.5)]:
    student(*cfg)
