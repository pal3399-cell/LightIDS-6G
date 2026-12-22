"""Latency/memory benchmark of the seed-0 models (one fresh single-threaded process per model, best of 3 repetitions).
Also checks that the stand-alone interpreter reproduces the predictions (accuracy on the benchmarked flows).
Usage: python3 -I bench_v2_all.py <dataset> <data_dir> <out_json>  -- run only on an otherwise idle machine."""
import sys, json, subprocess, re, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import train_test_split
from datasets import LOADERS

ds, ddir, out = sys.argv[1:4]
V2, V1 = "runs/v2/models", "runs/final/models"
_, y, _, _ = LOADERS[ds](ddir)
_, _, _, yte = train_test_split(np.zeros(len(y)), y, test_size=0.2, stratify=y, random_state=0)
N, W = 2000, 200


def run(script, model, feats):
    vals = []
    for _ in range(3):
        o = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), script), model, feats, str(N), str(W)], capture_output=True, text=True, check=True).stdout
        vals.append({k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", o)})
    best = min(vals, key=lambda d: d["latency_ms_mean"])
    best["reps"] = [v["latency_ms_mean"] for v in vals]
    best["bytes"] = os.path.getsize(model)
    if script == "bench_v2.py":
        p = np.load("runs/bench_v2_preds.npy")
        best["acc_on_bench_flows"] = float((p == yte[: len(p)]).mean())
    return best


R = {}
for name, script, model, feats in [
        ("v2", "bench_v2.py", f"{V2}/{ds}_v2.bin", f"{V2}/{ds}_test_grid.npy"),
        ("v2-A", "bench_v2.py", f"{V2}/{ds}_v2-A.bin", f"{V2}/{ds}_test_grid.npy"),
        ("XGBoost", "bench_v2.py", f"{V2}/{ds}_XGBoost.bin", f"{V2}/{ds}_test_float.npy"),
        ("v1", "bench.py", f"{V1}/{ds}_FS+P+Q+KD.bin", f"{V1}/{ds}_test_fs1.npy"),
        ("v1 bagged baseline", "bench.py", f"{V1}/{ds}_Baseline.bin", f"{V1}/{ds}_test_fs0.npy"),
        ("RF", "bench.py", f"{V1}/{ds}_RF.bin", f"{V1}/{ds}_test_fs0.npy")]:
    if os.path.exists(model):
        R[name] = run(script, model, feats)
        print(name, R[name], flush=True)
json.dump(R, open(out, "w"), indent=1)
