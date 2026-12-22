"""Empirical check of Propositions 1-3 on the seed-0 test partition.
Usage: python3 stab_v2.py <dataset> <data_dir> <settings_v2.json> <out_json>"""
import os
import sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb
from sklearn.model_selection import train_test_split
import lightids as L, boost as B
from datasets import LOADERS

ds, ddir, sfile, out = sys.argv[1:5]
S = json.load(open(sfile))
X, y, NAMES, cat = LOADERS[ds](ddir); C = len(NAMES)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
pp = L.Preprocessor(cat, "quantile"); Utr, Ute = B.to_grid(pp.fit_transform(Xtr)), B.to_grid(pp.transform(Xte))
R = {}
for name, hp in (("v2", dict(depth=S["depth"], eta=S["eta"], rounds=S["rounds"], beta=S["beta"])),
                 ("v2-A", dict(depth=S["A"]["depth"], eta=S["A"]["eta"], rounds=S["A"]["rounds"], beta=S["A"]["beta"]))):
    bst = B.train(Utr, ytr, C, 0, **hp)
    mq = B.Compact(bst, C, grid=True, leaf_bits=8, Xref=Utr)
    mf = B.Compact(bst, C, grid=True, leaf_bits=None, Xref=Utr)
    mq.base = mf.base  # same base scores
    lib = bst.predict(xgb.DMatrix(Ute), output_margin=True)
    Ff, Fq = mf.scores(Ute), mq.scores(Ute)
    eps = np.zeros(C)
    for t in mq.trees: eps[t["cls"]] += t["scale"] / 2
    srt = np.sort(Ff, 1); pred = Ff.argmax(1)
    margin = srt[:, -1] - srt[:, -2]
    other_eps = np.array([np.max(np.delete(eps, c)) for c in range(C)])
    need = eps[pred] + other_eps[pred]
    # comparisons per flow: depth of the reached leaf summed over trees
    depth_sum = np.zeros(len(Ute))
    for t in mq.trees:
        d = np.zeros(len(t["feat"]), int); st = [0]
        while st:
            n = st.pop()
            if t["feat"][n] >= 0:
                for k in (t["left"][n], t["right"][n]): d[k] = d[n] + 1; st.append(k)
        depth_sum += d[mq._route(t, Ute)]
    D, Rr = hp["depth"], hp["rounds"]
    R[name] = dict(
        grid_lib_max_abs_score_diff=float(np.abs(lib - Ff).max()),          # Prop. 1: stored float-leaf model vs library
        grid_pred_agree=float((lib.argmax(1) == pred).mean()),
        eps_max=float(eps.max()), eps_mean=float(eps.mean()),
        max_abs_leafq_score_diff=float(np.abs(Fq - Ff).max()),               # Prop. 2: observed vs bound
        bound_holds=bool((np.abs(Fq - Ff) <= eps[None, :] + 1e-9).all()),
        share_margin_below_bound=float((margin <= need).mean()),
        changed_by_leafq=float((Fq.argmax(1) != pred).mean()),
        size_bytes=mq.size_bytes(), size_bound=int(5 + 4 * C + Rr * C * (6 * 2 ** D + 4)),  # Prop. 3
        comparisons_mean=float(depth_sum.mean()), comparisons_bound=int(Rr * C * D), trees=len(mq.trees))
    print(ds, name, R[name], flush=True)
json.dump(R, open(out, "w"), indent=1)
