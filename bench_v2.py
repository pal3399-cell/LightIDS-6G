"""Single-flow inference benchmark for a serialized LightIDS-6G v2 model (compact boosted format of boost.py).
Pure Python + NumPy. Usage: python3 bench_v2.py <model.bin> <features.npy> [n=2000] [warmup=200]
features.npy: uint8 grid levels (grid models) or float32 scaled features (float models)."""
import os
import sys, time, struct
import numpy as np


def load(path):
    b = open(path, "rb").read()
    C, grid, lb = b[0], b[1], b[2]
    K = struct.unpack_from("<H", b, 3)[0]
    off = 5
    base = list(np.frombuffer(b, np.float32, C, off).astype(float)); off += 4 * C
    trees = []
    for k in range(K):
        sc = struct.unpack_from("<f", b, off)[0]; off += 4
        n = struct.unpack_from("<H", b, off)[0]; off += 2
        feat, thr, right, val = [], [], [], []
        for _ in range(n):
            if b[off] == 0xFF:
                off += 1
                v = struct.unpack_from("<b", b, off)[0] * sc if lb == 1 else struct.unpack_from("<f", b, off)[0]
                off += lb
                feat.append(-1); thr.append(0); right.append(0); val.append(v)
            else:
                f = b[off]; off += 1
                if grid: t = b[off]; off += 1
                else: t = struct.unpack_from("<f", b, off)[0]; off += 4
                r = struct.unpack_from("<H", b, off)[0]; off += 2
                feat.append(f); thr.append(t); right.append(r); val.append(0.0)
        trees.append((k % C, feat, thr, right, val))
    assert off == len(b), (off, len(b))
    return C, grid, base, trees


def predict_one(model, x):
    C, grid, base, trees = model
    S = list(base)
    if grid:
        for c, feat, thr, right, val in trees:
            i = 0
            while feat[i] >= 0:
                i = i + 1 if x[feat[i]] <= thr[i] else right[i]
            S[c] += val[i]
    else:
        for c, feat, thr, right, val in trees:
            i = 0
            while feat[i] >= 0:
                i = i + 1 if x[feat[i]] < thr[i] else right[i]
            S[c] += val[i]
    return max(range(C), key=S.__getitem__)


def vm(key):
    try:
        for line in open("/proc/self/status"):
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def main():
    base_rss = vm("VmRSS")
    path, feats = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    warm = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    model = load(path)
    A = np.load(feats)[: n + warm]
    X = A.astype(int).tolist() if model[1] else A.astype(np.float32).tolist()
    preds = [predict_one(model, x) for x in X[:warm]]
    lat = []
    for x in X[warm:warm + n]:
        t = time.perf_counter(); preds.append(predict_one(model, x)); lat.append((time.perf_counter() - t) * 1e3)
    lat = np.array(lat)
    os.makedirs("runs", exist_ok=True); np.save("runs/bench_v2_preds.npy", np.array(preds))
    print(f"latency_ms_mean={lat.mean():.4f} latency_ms_sd={lat.std(ddof=1):.4f} n={len(lat)} peak_rss_mb={vm('VmHWM'):.1f} base_rss_mb={base_rss:.1f}")


if __name__ == "__main__":
    main()
