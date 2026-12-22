"""Single-flow inference benchmark for a serialized LightIDS-6G model.
Runs on any machine with Python 3 and NumPy.
Usage: python3 bench.py <model.bin> <features.npy> [n_samples=2000] [warmup=200]
features.npy: preprocessed, feature-selected test vectors (float, shape n x d').
Reports mean/SD of per-flow latency (preprocessed vector -> class), and peak process RSS."""
import sys, time, struct, resource
import numpy as np


def load(path):
    b = open(path, "rb").read()
    C, thr_mode, bits, leaf_b = b[0], b[1], b[2], b[3]
    K = struct.unpack_from("<H", b, 4)[0]
    w = list(np.frombuffer(b, dtype=np.float32, count=K, offset=6).astype(float))
    s = sum(w); w = [x / s for x in w]
    off = 6 + 4 * K
    tb = {0: 4, 1: 1, 2: 2}[thr_mode]
    scale = 1.0 / (2 ** bits - 1) if thr_mode else 1.0
    trees = []
    for _ in range(K):
        n = struct.unpack_from("<H", b, off)[0]; off += 2
        feat, thr, right, leafval = [], [], [], []
        for _ in range(n):
            if b[off] == 0xFF:
                off += 1
                v = (np.frombuffer(b, np.uint8, C, off) / 255.0) if leaf_b == 1 else np.frombuffer(b, np.float32, C, off).astype(float)
                off += C * leaf_b
                feat.append(-1); thr.append(0.0); right.append(0); leafval.append(list(v))
            else:
                f = b[off]; off += 1
                if thr_mode == 0: t = struct.unpack_from("<f", b, off)[0]
                elif thr_mode == 1: t = b[off] * scale
                else: t = struct.unpack_from("<H", b, off)[0] * scale
                off += tb
                r = struct.unpack_from("<H", b, off)[0]; off += 2
                feat.append(f); thr.append(t); right.append(r); leafval.append(None)
        trees.append((feat, thr, right, leafval))
    assert off == len(b), (off, len(b))
    return C, w, trees


def predict_one(model, x):
    C, w, trees = model
    S = [0.0] * C
    for (feat, thr, right, leafval), a in zip(trees, w):
        i = 0
        while feat[i] >= 0:
            i = i + 1 if x[feat[i]] <= thr[i] else right[i]
        v = leafval[i]
        for c in range(C):
            S[c] += a * v[c]
    return max(range(C), key=S.__getitem__)


def vm(key):
    try:
        for line in open("/proc/self/status"):
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        return float("nan")
    return float("nan")


def main():
    base_rss = vm("VmRSS")  # interpreter and NumPy, before the model and the data are loaded
    path, feats = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    warm = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    model = load(path)
    X = np.load(feats)[: n + warm].tolist()
    for x in X[:warm]: predict_one(model, x)
    lat = []
    for x in X[warm:warm + n]:
        t = time.perf_counter(); predict_one(model, x); lat.append((time.perf_counter() - t) * 1e3)
    lat = np.array(lat)
    rss = None
    try:  # VmHWM is reset at exec, unlike ru_maxrss which a child inherits from its parent on Linux
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                rss = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    if rss is None:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"latency_ms_mean={lat.mean():.4f} latency_ms_sd={lat.std(ddof=1):.4f} n={len(lat)} peak_rss_mb={rss:.1f} base_rss_mb={base_rss:.1f}")


if __name__ == "__main__":
    main()
