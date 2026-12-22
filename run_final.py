"""Final experiments with the tuned settings.
Usage: python3 -I run_final.py <dataset> <data_dir> <settings_json> <out_dir> <seed> <mode: core|dprime|loco>"""
import sys, json, time, itertools, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import lightids as L
from datasets import LOADERS

ds, ddir, sfile, odir, SEED, MODE = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
S = json.load(open(sfile))
os.makedirs(odir, exist_ok=True)
OUT = f"{odir}/{ds}_{MODE}_s{SEED}.json"
t0 = time.time()
X, y, NAMES, cat = LOADERS[ds](ddir)
C = len(NAMES)
cat_idx = [list(X.columns).index(c) for c in cat]
Xtr_raw, Xte_raw, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
pp = L.Preprocessor(cat, S["scaling"])
Xtr, Xte = pp.fit_transform(Xtr_raw), pp.transform(Xte_raw)
R = dict(dataset=ds, seed=SEED, settings=S, n_train=len(ytr), n_test=len(yte), test_counts=np.bincount(yte, minlength=C).tolist())


def metrics(pred, yt=None):
    yt = yte if yt is None else yt
    p, r, f, _ = precision_recall_fscore_support(yt, pred, average="weighted", zero_division=0)
    return dict(acc=float(accuracy_score(yt, pred)), prec=float(p), rec=float(r), f1=float(f))


def prepare(feats, Xa, ya):
    A = Xa[:, feats]
    if S["smote"]:
        A, ya = SMOTE(random_state=SEED).fit_resample(A, ya)
    return A, ya


def build_variants(A, ya, combos):
    ens = L.train_ensemble(A, ya, C, SEED)
    tch = pT = None
    out = {}
    for p, q, kd in combos:
        m = ens
        if p: m = L.prune(m, S["tau"])
        if q: m = L.quantize(m, S["bits"])
        if kd:
            if tch is None:
                tch = L.train_teacher(A, ya, C, SEED)
                pT = L.teacher_proba(tch, A, C)
            m = L.distill(m, A, ya, pT, S["alpha"], S["T"])
        out[(p, q, kd)] = m
    return out, tch


def log(msg):
    print(msg, round(time.time() - t0), flush=True)


BIG = len(Xtr) > 150000  # IoT-23: the SVM runs as a separate job (mode "svm") because of memory
prev = json.load(open(OUT)) if (MODE == "core" and os.path.exists(OUT)) else None
RESUME = bool(prev) and len(prev.get("configs", {})) == 17 and "analysis" in prev and "teacher_fs1" in prev
if MODE == "core" and RESUME:  # the tree-ensemble part of an interrupted run is complete; only the baselines are missing
    R = prev
    log("resumed: ensemble part already complete")
if MODE == "core" and not RESUME:
    feats, mi = L.select_features(Xtr, ytr, S["dprime"], cat_idx)
    R["selected"], R["mi_bits"] = feats, mi.tolist()
    R["configs"] = {}
    combos = list(itertools.product([0, 1], repeat=3))
    for fs in (0, 1):
        fl = feats if fs else list(range(Xtr.shape[1]))
        A, ya = prepare(fl, Xtr, ytr)
        V, tch = build_variants(A, ya, combos)
        T = Xte[:, fl]
        R[f"teacher_fs{fs}"] = metrics(L.teacher_proba(tch, T, C).argmax(1))
        for (p, q, kd), m in V.items():
            name = "+".join(n for n, f in zip(["FS", "P", "Q", "KD"], [fs, p, q, kd]) if f) or "Baseline"
            pred = m.predict(T)
            R["configs"][name] = dict(metrics(pred), bytes=m.size_bytes(), nodes=m.n_nodes())
            if SEED == 0:
                os.makedirs(f"{odir}/models", exist_ok=True)
                open(f"{odir}/models/{ds}_{name}.bin", "wb").write(L.serialize(m))
                np.save(f"{odir}/models/{ds}_test_fs{fs}.npy", T[:5000].astype(np.float32))
            if name in ("Baseline", "FS+P+Q+KD"):
                pr, rc, f1, _ = precision_recall_fscore_support(yte, pred, labels=range(C), zero_division=0)
                R["configs"][name].update(perclass=dict(prec=pr.tolist(), rec=rc.tolist(), f1=f1.tolist()),
                                          confusion=confusion_matrix(yte, pred, labels=range(C)).tolist())
        if fs:  # control: leaf refit with hard labels only (alpha = 1), no teacher
            ctl = L.distill(V[(1, 1, 0)], A, ya, np.zeros((len(A), C)), 1.0, 1.0)
            R["configs"]["FS+P+Q+LR(no teacher)"] = dict(metrics(ctl.predict(T)), bytes=ctl.size_bytes(), nodes=ctl.n_nodes())
        if fs:  # stability quantities, FS -> FS+P -> FS+P+Q (test partition)
            base, pr_, pq = V[(0, 0, 0)], V[(1, 0, 0)], V[(1, 1, 0)]
            wt = base.w / base.w.sum()
            S0 = base.scores(T); srt = np.sort(S0, 1); mg = srt[:, -1] - srt[:, -2]
            An = dict(margin={str(g): float((mg < g).mean()) for g in (0.1, 0.25, 0.5)})
            dp = rho = dq = pathq = 0.0
            for a0, a1, a2, w in zip(base.trees, pr_.trees, pq.trees, wt):
                l0, l1, l2 = L.route(a0, T), L.route(a1, T), L.route(a2, T)
                dp += w * (0.5 * np.abs(a0["val"][l0] - a1["val"][l1]).sum(1)).mean(); rho += w * (l0 != l1).mean()
                dq += w * (0.5 * np.abs(a1["val"][l1] - a2["val"][l2]).sum(1)).mean(); pathq += w * (l1 != l2).mean()
            An.update(delta_prune=float(dp), rho_prune=float(rho), changed_prune=float((pr_.predict(T) != base.predict(T)).mean()),
                      delta_quant=float(dq), path_quant=float(pathq), changed_quant=float((pq.predict(T) != pr_.predict(T)).mean()))
            tp = np.mean([(L.route(a1, A[idx]) != L.route(a2, A[idx])).mean() for a1, a2, idx in zip(pr_.trees[:10], pq.trees[:10], base.bags[:10])])
            An["train_path_quant"] = float(tp)
            R["analysis"] = An
        log(f"fs{fs} done")
        json.dump(R, open(OUT, "w"))
if MODE == "core":
    # baselines on all features, same preprocessing and oversampling
    A, ya = prepare(list(range(Xtr.shape[1])), Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=SEED).fit(A, ya)
    R["rf"] = metrics(rf.predict(Xte)); log("rf")
    del rf
    json.dump(R, open(OUT, "w"))
    from sklearn.kernel_approximation import Nystroem
    from sklearn.svm import LinearSVC
    from sklearn.pipeline import make_pipeline
    if BIG:
        R["svm"] = None  # separate job
    import fcntl
    if len(A) > 150000:  # memory: the Nystrom features of the full partition would not fit; stratified subsample
        from sklearn.model_selection import train_test_split as _tts
        A, _, ya, _ = _tts(A, ya, train_size=120000, stratify=ya, random_state=SEED)
    R["svm_train_n"] = int(len(A))
    gamma = 1.0 / (A.shape[1] * A.var())
    with open("runs/lightids_svm.lock", "w") as lk:
      if not BIG:  # the SVM step needs ~3.5 GB; run one at a time
        fcntl.flock(lk, fcntl.LOCK_EX)
        svm = make_pipeline(Nystroem(gamma=gamma, n_components=1000, random_state=SEED), LinearSVC(C=1.0, dual=False, max_iter=2000)).fit(A, ya)
        R["svm"] = metrics(svm.predict(Xte))
        del svm
        fcntl.flock(lk, fcntl.LOCK_UN)
    log("svm")
    # the LSTM baseline is trained separately with early stopping (lstm_baseline.py)



if MODE == "svm":
    import gc
    from sklearn.kernel_approximation import Nystroem
    from sklearn.svm import LinearSVC
    from sklearn.pipeline import make_pipeline
    A, ya = Xtr, ytr
    if len(A) > 150000:
        from sklearn.model_selection import train_test_split as _tts
        A, _, ya, _ = _tts(A, ya, train_size=120000, stratify=ya, random_state=SEED)
    A = A.copy(); del X, Xtr_raw, Xte_raw; gc.collect()
    R["svm_train_n"] = int(len(A))
    gamma = 1.0 / (A.shape[1] * A.var())
    svm = make_pipeline(Nystroem(gamma=gamma, n_components=1000, random_state=SEED), LinearSVC(C=1.0, dual=False, max_iter=2000)).fit(A, ya)
    R["svm"] = metrics(svm.predict(Xte))
    log("svm")

elif MODE == "dprime":
    R["dprime"] = {}
    for dp in (10, 15, 20, 25, 30, Xtr.shape[1]):
        feats, _ = L.select_features(Xtr, ytr, dp, cat_idx)
        A, ya = prepare(feats, Xtr, ytr)
        m = L.train_ensemble(A, ya, C, SEED)
        R["dprime"][str(dp)] = dict(metrics(m.predict(Xte[:, feats])), bytes=m.size_bytes(), feats=feats)
        log(f"dprime {dp}")
    feats, _ = L.select_features(Xtr, ytr, 25, cat_idx, eps=1.0)
    A, ya = prepare(feats, Xtr, ytr)
    m = L.train_ensemble(A, ya, C, SEED)
    R["dprime"]["25_filter"] = dict(metrics(m.predict(Xte[:, feats])), bytes=m.size_bytes(), feats=feats)

elif MODE == "loco":
    R["loco"] = {}
    for c in range(1, C):
        keep = ytr != c
        feats, _ = L.select_features(Xtr[keep], ytr[keep], S["dprime"], cat_idx)
        A, ya = prepare(feats, Xtr[keep], ytr[keep])
        V, _ = build_variants(A, ya, [(1, 1, 1)])
        pred = V[(1, 1, 1)].predict(Xte[:, feats])
        R["loco"][NAMES[c]] = dict(unseen_detect=float((pred[yte == c] != 0).mean()), n=int((yte == c).sum()),
                                   normal_fpr=float((pred[yte == 0] != 0).mean()))
        log(f"loco {NAMES[c]} {R['loco'][NAMES[c]]}")
        json.dump(R, open(OUT, "w"))

R["time"] = time.time() - t0
json.dump(R, open(OUT, "w"))
log("done")
