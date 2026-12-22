"""Final test-partition experiments for the improved method (LightIDS-6G v2) and the reproduced state-of-the-art baselines.
Usage: python3 run_v2.py <dataset> <data_dir> <settings_v2.json> <out_dir> <seed>
Same stratified 80/20 split (random_state = seed) and the same training-only preprocessing as the v1 runs, so results are paired."""
import sys, json, time, os, gc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score, confusion_matrix
import lightids as L, boost as B
from datasets import LOADERS

ds, ddir, sfile, odir, SEED = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
S = json.load(open(sfile))
os.makedirs(odir, exist_ok=True); os.makedirs(f"{odir}/models", exist_ok=True)
OUT = f"{odir}/{ds}_s{SEED}.json"
t0 = time.time()
X, y, NAMES, cat = LOADERS[ds](ddir)
C = len(NAMES)
cat_idx = [list(X.columns).index(c) for c in cat]
Xtr_raw, Xte_raw, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
del X; gc.collect()
pp = L.Preprocessor(cat, "quantile")
Xtr, Xte = pp.fit_transform(Xtr_raw), pp.transform(Xte_raw)
del Xtr_raw, Xte_raw; gc.collect()
Utr, Ute = B.to_grid(Xtr), B.to_grid(Xte)
R = json.load(open(OUT)) if os.path.exists(OUT) else dict(dataset=ds, seed=SEED, settings=S, n_train=len(ytr), n_test=len(yte), m={})


def log(msg):
    print(f"[{ds} s{SEED}] {msg} {round(time.time() - t0)}s", flush=True)


def metrics(pred, **extra):
    p, r, f, _ = precision_recall_fscore_support(yte, pred, average="weighted", zero_division=0)
    pr, rc, fc, _ = precision_recall_fscore_support(yte, pred, labels=range(C), zero_division=0)
    d = dict(acc=float(accuracy_score(yte, pred)), prec=float(p), rec=float(r), f1=float(f),
             mf1=float(f1_score(yte, pred, average="macro", labels=range(C), zero_division=0)),
             rec_c=rc.tolist(), f1_c=fc.tolist())
    d.update(extra)
    return d


def done(name):
    return name in R["m"]


def save():
    R["time"] = time.time() - t0
    json.dump(R, open(OUT, "w"))


def v2(name, U, V, grid=True, leaf_bits=8, **kw):
    if done(name): return
    t = time.time()
    hp = dict(depth=S["depth"], eta=S["eta"], rounds=S["rounds"], beta=S["beta"], gamma=S.get("gamma", 0.0))
    hp.update(kw)
    bst = B.train(U, ytr, C, SEED, **hp)
    m = B.Compact(bst, C, grid=grid, leaf_bits=leaf_bits, Xref=U)
    pred = m.predict(V)
    lib = bst.predict(xgb.DMatrix(V)).argmax(1)
    R["m"][name] = metrics(pred, bytes=m.size_bytes(), nodes=m.n_nodes(), agree_lib=float((pred == lib).mean()), acc_lib=float(accuracy_score(yte, lib)), train_s=time.time() - t, hp=hp)
    if name in ("v2", "v2-A") and SEED == 0:
        open(f"{odir}/models/{ds}_{name}.bin", "wb").write(m.serialize())
        np.save(f"{odir}/models/{ds}_test_grid.npy", V[:5000].astype(np.uint8))
        R["m"][name]["confusion"] = confusion_matrix(yte, pred, labels=range(C)).tolist()
    log(f"{name} acc={R['m'][name]['acc']:.5f} mf1={R['m'][name]['mf1']:.4f} KB={R['m'][name]['bytes']/1024:.1f}")
    save()


# ---------------- improved method and its ablation
v2("v2", Utr, Ute)                                                        # full method (operating point S)
v2("v2-A", Utr, Ute, depth=S["A"]["depth"], eta=S["A"]["eta"], rounds=S["A"]["rounds"], beta=S["A"]["beta"])  # accuracy point
v2("v2 -grid", Xtr.astype(np.float32), Xte.astype(np.float32), grid=False)  # float inputs and float32 thresholds
v2("v2 -cw", Utr, Ute, beta=S.get("abl_beta", 0.0))                                       # no class weighting
v2("v2 -int8leaf", Utr, Ute, leaf_bits=None)                              # float32 leaves
if not done("v2 +FS"):
    feats, _ = L.select_features(Xtr, ytr, 20, cat_idx)
    R["fs_feats"] = feats
    bst = B.train(Utr[:, feats], ytr, C, SEED, depth=S["depth"], eta=S["eta"], rounds=S["rounds"], beta=S["beta"])
    m = B.Compact(bst, C, Xref=Utr[:, feats]); R["m"]["v2 +FS"] = metrics(m.predict(Ute[:, feats]), bytes=m.size_bytes(), nodes=m.n_nodes())
    log(f"v2 +FS acc={R['m']['v2 +FS']['acc']:.5f}"); save()

# ---------------- reproduced state-of-the-art baselines (all features, float inputs, same split)
if not done("XGBoost"):
    t = time.time()
    p = dict(objective="multi:softprob", num_class=C, max_depth=8, eta=0.1, tree_method="hist", subsample=0.8, colsample_bytree=0.8, nthread=2, seed=SEED)
    bst = xgb.train(p, xgb.DMatrix(Xtr, label=ytr), 400)
    m = B.Compact(bst, C, grid=False, leaf_bits=None, Xref=Xtr.astype(np.float32))
    R["m"]["XGBoost"] = metrics(bst.predict(xgb.DMatrix(Xte)).argmax(1), bytes=m.size_bytes(), nodes=m.n_nodes(), train_s=time.time() - t)
    if SEED == 0: open(f"{odir}/models/{ds}_XGBoost.bin", "wb").write(m.serialize()); np.save(f"{odir}/models/{ds}_test_float.npy", Xte[:5000].astype(np.float32))
    del bst, m; gc.collect(); log("XGBoost"); save()
if not done("LightGBM"):
    import lightgbm as lgb
    t = time.time()
    g = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           max_delta_step=1.0, n_jobs=2, verbose=-1, random_state=SEED).fit(Xtr, ytr)  # leaf-output cap: default diverges on IoT-23
    dm = g.booster_.dump_model()["tree_info"]
    nl = sum(ti["num_leaves"] for ti in dm)
    R["m"]["LightGBM"] = metrics(g.predict(Xte), bytes=int(6 + 4 * C + len(dm) * 6 + (nl - len(dm)) * 7 + nl * 5), train_s=time.time() - t, capped=True)
    del g; gc.collect(); log("LightGBM"); save()


def forest(name, est):
    if done(name): return
    t = time.time()
    est.fit(Xtr, ytr)
    pred = est.predict(Xte)
    nodes = sum(e.tree_.node_count for e in est.estimators_) if hasattr(est, "estimators_") else est.tree_.node_count
    leaves = sum((e.tree_.children_left == -1).sum() for e in est.estimators_) if hasattr(est, "estimators_") else (est.tree_.children_left == -1).sum()
    # same compact format as v1 (float32 thresholds, uint8 leaf distributions): internal 7 B, leaf 1 + C B, 2 B per tree, 4 B weight
    ntree = len(est.estimators_) if hasattr(est, "estimators_") else 1
    size = int(6 + ntree * 6 + (nodes - leaves) * 7 + leaves * (1 + C))
    R["m"][name] = metrics(pred, bytes=size, nodes=int(nodes), train_s=time.time() - t)
    log(name); save()


from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
forest("RF", RandomForestClassifier(100, n_jobs=2, random_state=SEED))
gc.collect()
forest("ExtraTrees", ExtraTreesClassifier(100, n_jobs=2, random_state=SEED))
gc.collect()
forest("DT", DecisionTreeClassifier(min_samples_leaf=5, random_state=SEED))
# size-matched forests (budget ~ the v2 model): shallow small forests
forest("RF-small", RandomForestClassifier(10, max_depth=8, n_jobs=2, random_state=SEED))
forest("DT-small", DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=SEED))
if not done("XGB-float-small"):  # same budget as v2 but conventional float pipeline (no grid, no weights, float leaves)
    v2("XGB-float-small", Xtr.astype(np.float32), Xte.astype(np.float32), grid=False, leaf_bits=None, beta=0.0)
if not done("MLP"):
    from sklearn.neural_network import MLPClassifier
    t = time.time()
    Am, ym = Xtr, ytr
    if len(ytr) > 150000:  # same protocol as the SVM and LSTM baselines: stratified 120k training subsample
        Am, _, ym, _ = train_test_split(Xtr, ytr, train_size=120000, stratify=ytr, random_state=SEED)
    R["mlp_train_n"] = int(len(ym))
    mlp = MLPClassifier((256, 128), early_stopping=True, max_iter=100, random_state=SEED).fit(Am, ym)
    npar = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
    R["m"]["MLP"] = metrics(mlp.predict(Xte), bytes=int(4 * npar), train_s=time.time() - t)
    log("MLP"); save()
save(); log("done")
