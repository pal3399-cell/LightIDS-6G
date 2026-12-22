"""Aggregate v2 results over seeds: mean, SD, paired t-tests (and Cohen's d) of the proposed models against every baseline."""
import os
import sys, json, numpy as np
from scipy import stats

ds = sys.argv[1]
seeds = [0, 1, 2, 3, 4]
runs = [json.load(open(f"runs/v2/{ds}_s{s}.json")) for s in seeds]
v1 = []
for s in seeds:
    try:
        d = json.load(open(f"runs/final/{ds}_core_s{s}.json")); v1.append(d)
    except FileNotFoundError:
        v1.append(None)
names = list(runs[0]["m"])
A = {n: {k: np.array([r["m"][n][k] for r in runs]) for k in ("acc", "mf1", "f1", "bytes")} for n in names}
RI = int(np.argmin(v1[0]["test_counts"])) if v1[0] else len(runs[0]["m"]["v2"]["rec_c"]) - 1
for n in names:
    A[n]["rare"] = np.array([r["m"][n]["rec_c"][RI] for r in runs])
if all(v1):
    for key, lab in (("FS+P+Q+KD", "v1 (LightIDS-6G, previous)"), ("Baseline", "v1 bagged baseline")):
        A[lab] = dict(acc=np.array([d["configs"][key]["acc"] for d in v1]), f1=np.array([d["configs"][key]["f1"] for d in v1]),
                      bytes=np.array([d["configs"][key]["bytes"] for d in v1]), mf1=np.array([np.nan] * 5), rare=np.array([np.nan] * 5))
        if "perclass" in v1[0]["configs"][key]:
            pc = [d["configs"][key]["perclass"]["f1"] for d in v1]
            A[lab]["mf1"] = np.array([np.mean(p) for p in pc])
            A[lab]["rare"] = np.array([d["configs"][key]["perclass"]["rec"][RI] for d in v1])
    import os
    LS = [json.load(open(f"runs/final/{ds}_lstm_s{s}.json")) for s in seeds] if all(os.path.exists(f"runs/final/{ds}_lstm_s{s}.json") for s in seeds) else None
    if LS:
        A["LSTM"] = dict(acc=np.array([d["lstm"]["acc"] for d in LS]), f1=np.array([d["lstm"]["f1"] for d in LS]), bytes=np.array([np.nan] * 5),
                         mf1=np.array([np.nan] * 5), rare=np.array([np.nan] * 5))
    if v1[0].get("svm"):
        A["SVM"] = dict(acc=np.array([d["svm"]["acc"] for d in v1]), f1=np.array([d["svm"]["f1"] for d in v1]), bytes=np.array([np.nan] * 5),
                        mf1=np.array([np.nan] * 5), rare=np.array([np.nan] * 5))


def test(a, b):
    d = a - b
    if np.allclose(d, 0) or np.isnan(d).any():
        return dict(diff=float(np.nanmean(d)), p=float("nan"), d=float("nan"))
    t, p = stats.ttest_rel(a, b)
    return dict(diff=float(d.mean()), p=float(p), d=float(d.mean() / d.std(ddof=1)), ci=[float(x) for x in stats.t.interval(0.95, 4, d.mean(), stats.sem(d))])


out = dict(summary={}, tests={})
for n, v in A.items():
    out["summary"][n] = {k: [float(np.nanmean(x)), float(np.nanstd(x, ddof=1))] for k, x in v.items() if x is not None}
for prop in ("v2", "v2-A"):
    out["tests"][prop] = {n: dict(acc=test(A[prop]["acc"], A[n]["acc"]), mf1=test(A[prop]["mf1"], A[n]["mf1"])) for n in A if n != prop}
json.dump(out, open(f"runs/v2/{ds}_agg.json", "w"), indent=1)
print(f"{'model':28s} {'acc%':>14s} {'macroF1':>14s} {'rare rec':>9s} {'KB':>9s} | v2 dAcc p | v2-A dAcc p")
for n in sorted(A, key=lambda n: -np.nanmean(A[n]["acc"])):
    s = out["summary"][n]
    t1 = out["tests"]["v2"].get(n, {}).get("acc", {}); t2 = out["tests"]["v2-A"].get(n, {}).get("acc", {})
    print(f"{n:28s} {100*s['acc'][0]:7.3f}±{100*s['acc'][1]:.3f} {s['mf1'][0]:7.4f}±{s['mf1'][1]:.4f} {s['rare'][0]:9.3f} {s['bytes'][0]/1024:9.1f} | "
          f"{100*t1.get('diff', 0):+.3f} {t1.get('p', float('nan')):.3g} | {100*t2.get('diff', 0):+.3f} {t2.get('p', float('nan')):.3g}")
