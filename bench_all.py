"""Benchmarks every seed-0 configuration with bench.py (one fresh process per model) and serializes the
Random Forest baseline in the same format. Run only when the machine is otherwise idle.
Usage: python3 -I bench_all.py <data_dir> <settings_json> <final_dir> <out_json>"""
import sys, json, subprocess, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import lightids as L
from datasets import LOADERS

ddir, sfile, fdir, out = sys.argv[1:5]
S = json.load(open(sfile))
mdir = f"{fdir}/models"
BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench.py")


def bench(model, feats, n=2000, warm=200, reps=3):
    vals = []
    for _ in range(reps):
        o = subprocess.run([sys.executable, "-I", BENCH, model, feats, str(n), str(warm)], capture_output=True, text=True, check=True).stdout
        vals.append({k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", o)})
    best = min(vals, key=lambda d: d["latency_ms_mean"])  # least-disturbed repetition
    return dict(best, reps=[v["latency_ms_mean"] for v in vals])


R = {}
# Random Forest baseline (seed 0, all features, same preprocessing), converted to the ensemble format
X, y, names, cat = LOADERS["nslkdd"](ddir)
C = len(names)
Xtr_raw, Xte_raw, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
pp = L.Preprocessor(cat, S["scaling"])
Xtr, Xte = pp.fit_transform(Xtr_raw), pp.transform(Xte_raw)
rf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=0).fit(Xtr, ytr)
trees = []
for est in rf.estimators_:
    t = est.tree_
    assert t.node_count < 65535
    v = t.value[:, 0, :] / t.value[:, 0, :].sum(1, keepdims=True)
    trees.append(dict(feat=t.feature.astype(np.int64), thr=t.threshold.astype(float), left=t.children_left.astype(np.int64),
                      right=t.children_right.astype(np.int64), val=v, nw=None, imp=None, bits=None, leaf_bits=None))
ens = L.Ensemble(trees, np.ones(len(trees)), None, C)
agree = float((ens.predict(Xte) == rf.predict(Xte)).mean())
open(f"{mdir}/nslkdd_RF.bin", "wb").write(L.serialize(ens))
R["RF"] = dict(bytes=os.path.getsize(f"{mdir}/nslkdd_RF.bin"), nodes=ens.n_nodes(), agree_with_sklearn=agree)
R["RF"].update(bench(f"{mdir}/nslkdd_RF.bin", f"{mdir}/nslkdd_test_fs0.npy"))
print("RF", R["RF"], flush=True)
for f in sorted(os.listdir(mdir)):
    if not f.endswith(".bin") or f == "nslkdd_RF.bin":
        continue
    name = f[len("nslkdd_"):-4]
    feats = f"{mdir}/nslkdd_test_fs{1 if name.startswith('FS') else 0}.npy"
    R[name] = dict(bytes=os.path.getsize(f"{mdir}/{f}"), **bench(f"{mdir}/{f}", feats))
    print(name, R[name], flush=True)
json.dump(R, open(out, "w"), indent=1)
