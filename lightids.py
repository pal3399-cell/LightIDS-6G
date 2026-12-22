"""LightIDS-6G reference implementation.

Pipeline (Algorithm 1 of the manuscript):
  Phase 0  stratified split, preprocessing fitted on the training partition only
  Phase 1  mutual-information feature ranking (optional redundancy filter)
  Phase 2  bagged CART ensemble, out-of-bag tree weights
  Phase 3  structured pruning with I(n) = p(n) * DeltaGini(n) < tau
  Phase 4  b-bit uniform quantization of split thresholds (nearest level)
  Phase 5  structure-preserving distillation by closed-form leaf refit (Algorithm 2)
Model size is the length of the binary serialization produced by serialize().
"""
import numpy as np
from math import ceil, log2
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mutual_info_score
from sklearn.preprocessing import QuantileTransformer

ETA = 1e-6


# ---------------------------------------------------------------- Phase 0
class Preprocessor:
    """Integer-encodes categorical columns and scales every feature to [0, 1].
    scaling: 'minmax' | 'log-minmax' | 'quantile'. Fitted on training data only."""

    def __init__(self, cat_cols, scaling):
        self.cat_cols, self.scaling = list(cat_cols), scaling

    def fit_transform(self, X):
        X = X.copy()
        self.codes = {}
        for c in self.cat_cols:
            self.codes[c] = {v: i for i, v in enumerate(sorted(X[c].astype(str).unique()))}
            X[c] = X[c].astype(str).map(self.codes[c])
        A = X.values.astype(float)
        self.num = np.array([c not in self.cat_cols for c in X.columns])
        if self.scaling == "quantile":
            self.qt = QuantileTransformer(n_quantiles=1000, output_distribution="uniform", subsample=200000, random_state=0)
            A[:, self.num] = self.qt.fit_transform(A[:, self.num])
        elif self.scaling == "log-minmax":
            A[:, self.num] = np.sign(A[:, self.num]) * np.log1p(np.abs(A[:, self.num]))
        self.lo, self.hi = A.min(0), A.max(0)
        self.rng = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        return (A - self.lo) / self.rng

    def transform(self, X):
        X = X.copy()
        for c in self.cat_cols:
            X[c] = X[c].astype(str).map(self.codes[c]).fillna(-1)
        A = X.values.astype(float)
        if self.scaling == "quantile":
            A[:, self.num] = self.qt.transform(A[:, self.num])
        elif self.scaling == "log-minmax":
            A[:, self.num] = np.sign(A[:, self.num]) * np.log1p(np.abs(A[:, self.num]))
        return np.clip((A - self.lo) / self.rng, 0, 1)


# ---------------------------------------------------------------- Phase 1
def discretize(X, cat_idx):
    nb = ceil(log2(len(X))) + 1
    D = np.empty(X.shape, dtype=np.int64)
    for j in range(X.shape[1]):
        D[:, j] = np.round(X[:, j] * 1e6).astype(np.int64) if j in cat_idx else np.minimum((X[:, j] * nb).astype(np.int64), nb - 1)
    return D


def mi_ranking(X, y, cat_idx):
    D = discretize(X, cat_idx)
    mi = np.array([mutual_info_score(D[:, j], y) for j in range(X.shape[1])]) / np.log(2)
    return mi, D


def select_features(X, y, dprime, cat_idx, eps=None):
    mi, D = mi_ranking(X, y, cat_idx)
    order = np.argsort(-mi, kind="stable")
    if dprime >= X.shape[1]:
        return list(range(X.shape[1])), mi
    if eps is None:
        return sorted(order[:dprime].tolist()), mi
    S, rej = [], []
    for j in order:
        if len(S) == dprime:
            break
        if all(mutual_info_score(D[:, j], D[:, s]) / np.log(2) < eps for s in S):
            S.append(int(j))
        else:
            rej.append(int(j))
    S += rej[: dprime - len(S)]
    return sorted(S), mi


# ---------------------------------------------------------------- tree containers
def _copy(t):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t.items()}


def tree_from_sklearn(est, C):
    t = est.tree_
    v = np.zeros((t.node_count, C))
    v[:, est.classes_] = t.value[:, 0, :]
    v = v / np.maximum(v.sum(1, keepdims=True), 1e-12)
    return dict(feat=t.feature.astype(np.int64), thr=t.threshold.astype(float), left=t.children_left.astype(np.int64),
                right=t.children_right.astype(np.int64), val=v, nw=t.weighted_n_node_samples.astype(float),
                imp=t.impurity.astype(float), bits=None, leaf_bits=None)


def route(t, X):
    node = np.zeros(len(X), dtype=np.int64)
    act = np.arange(len(X))
    act = act[t["left"][node[act]] != -1]
    while len(act):
        n = node[act]
        nxt = np.where(X[act, t["feat"][n]] <= t["thr"][n], t["left"][n], t["right"][n])
        node[act] = nxt
        act = act[t["left"][nxt] != -1]
    return node


def live_nodes(t):
    live = np.zeros(len(t["feat"]), bool)
    st = [0]
    while st:
        n = st.pop()
        live[n] = True
        if t["left"][n] != -1:
            st += [t["left"][n], t["right"][n]]
    return live


class Ensemble:
    def __init__(self, trees, weights, bags, C):
        self.trees, self.w, self.bags, self.C = trees, np.asarray(weights, float), bags, C

    def scores(self, X):
        wt = self.w / self.w.sum()
        S = np.zeros((len(X), self.C))
        for t, a in zip(self.trees, wt):
            S += a * t["val"][route(t, X)]
        return S

    def predict(self, X):
        return self.scores(X).argmax(1)

    def n_nodes(self):
        return int(sum(live_nodes(t).sum() for t in self.trees))

    def size_bytes(self):
        return len(serialize(self))

    def derive(self, trees, weights=None):
        return Ensemble(trees, self.w if weights is None else weights, self.bags, self.C)


# ---------------------------------------------------------------- Phase 2
def oob_weights(trees, bags, X, y):
    w = []
    for t, idx in zip(trees, bags):
        m = np.ones(len(X), bool)
        m[idx] = False
        w.append((t["val"][route(t, X[m])].argmax(1) == y[m]).mean() if m.any() else 1.0)
    return np.array(w)


def train_ensemble(X, y, C, seed, K=50, max_depth=15, min_split=10, min_leaf=5):
    rs = np.random.RandomState(seed)
    trees, bags = [], []
    for _ in range(K):
        idx = rs.randint(0, len(X), len(X))
        est = DecisionTreeClassifier(criterion="gini", max_depth=max_depth, min_samples_split=min_split,
                                     min_samples_leaf=min_leaf, random_state=rs.randint(1 << 30)).fit(X[idx], y[idx])
        trees.append(tree_from_sklearn(est, C))
        bags.append(idx)
    return Ensemble(trees, oob_weights(trees, bags, X, y), bags, C)


# ---------------------------------------------------------------- Phase 3
def prune(ens, tau):
    out = []
    for t0 in ens.trees:
        t = _copy(t0)
        N = t["nw"][0]
        st = [0]
        while st:
            n = st.pop()
            l, r = t["left"][n], t["right"][n]
            if l == -1:
                continue
            gain = t["imp"][n] - (t["nw"][l] * t["imp"][l] + t["nw"][r] * t["imp"][r]) / t["nw"][n]
            if (t["nw"][n] / N) * gain < tau:
                t["left"][n] = t["right"][n] = -1
            else:
                st += [l, r]
        out.append(t)
    return ens.derive(out)


# ---------------------------------------------------------------- Phase 4
def quantize(ens, bits):
    step = 1.0 / (2 ** bits - 1)
    out = []
    for t0 in ens.trees:
        t = _copy(t0)
        t["thr"] = np.round(t["thr"] / step) * step
        t["bits"] = bits
        out.append(t)
    return ens.derive(out)


# ---------------------------------------------------------------- Phase 5
def soften(pT, T):
    s = (pT + ETA) ** (1.0 / T)
    return s / s.sum(1, keepdims=True)


def distill(ens, X, y, pT, alpha, T, leaf_bits=8):
    q = alpha * np.eye(ens.C)[y] + (1 - alpha) * soften(pT, T)
    out = []
    for t0, idx in zip(ens.trees, ens.bags):
        t = _copy(t0)
        leaf = route(t, X[idx])
        val = t["val"].copy()
        sums = np.zeros_like(val)
        np.add.at(sums, leaf, q[idx])
        cnt = np.bincount(leaf, minlength=len(val))
        nz = cnt > 0
        val[nz] = sums[nz] / cnt[nz, None]
        if leaf_bits:
            L = 2 ** leaf_bits - 1
            val = np.round(val * L) / L
            t["leaf_bits"] = leaf_bits
        t["val"] = val
        out.append(t)
    return ens.derive(out, oob_weights(out, ens.bags, X, y))


# ---------------------------------------------------------------- serialization
def serialize(ens):
    """Compact binary format. Header: C, threshold mode (0 float32 / 1 uint8 level / 2 uint16 level), bits,
    leaf bytes per class (1 or 4), K (uint16); then K float32 tree weights. Per tree: node count (uint16); per live node in pre-order:
    internal = feature (uint8) + threshold (float32, or uint8/uint16 level index when quantized) + right-child offset (uint16);
    leaf = 0xFF marker + class distribution (float32 per class, or uint8 per class when leaf_bits=8).
    Tree weights: float32 each."""
    t0 = ens.trees[0]
    thr_mode = 0 if t0["bits"] is None else (1 if t0["bits"] <= 8 else 2)
    header = bytes([ens.C, thr_mode, t0["bits"] or 0, 1 if t0["leaf_bits"] == 8 else 4]) + np.uint16(len(ens.trees)).tobytes()
    chunks = [header, ens.w.astype(np.float32).tobytes()]
    for t in ens.trees:
        order = []
        st = [0]
        while st:
            n = st.pop()
            order.append(n)
            if t["left"][n] != -1:
                st += [t["right"][n], t["left"][n]]
        pos = {n: i for i, n in enumerate(order)}
        buf = [np.uint16(len(order)).tobytes()]
        for n in order:
            if t["left"][n] == -1:
                v = t["val"][n]
                buf.append(b"\xff" + ((np.round(v * 255).astype(np.uint8)).tobytes() if t["leaf_bits"] == 8 else v.astype(np.float32).tobytes()))
            else:
                if t["bits"] is None:
                    thr = np.float32(t["thr"][n]).tobytes()
                else:
                    lvl = int(round(t["thr"][n] * (2 ** t["bits"] - 1)))
                    thr = np.uint8(lvl).tobytes() if t["bits"] <= 8 else np.uint16(lvl).tobytes()
                buf.append(np.uint8(t["feat"][n]).tobytes() + thr + np.uint16(pos[t["right"][n]]).tobytes())
        chunks.append(b"".join(buf))
    return b"".join(chunks)


# ---------------------------------------------------------------- teacher
def train_teacher(X, y, C, seed, K_T=200, max_depth=25, n_jobs=1):
    from sklearn.ensemble import BaggingClassifier
    m = BaggingClassifier(DecisionTreeClassifier(max_depth=max_depth), n_estimators=K_T, n_jobs=n_jobs, random_state=seed).fit(X, y)
    return m


def teacher_proba(m, X, C):
    p = np.zeros((len(X), C))
    p[:, m.classes_] = m.predict_proba(X)
    return p
