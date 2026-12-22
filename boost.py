"""LightIDS-6G v2 (improved method): grid-aligned, class-weighted boosted compact ensemble.

  Phase 0  stratified split; quantile scaling fitted on the training partition; inputs mapped to the 8-bit grid
           u = round(255 * x) in {0..255} (quantization-aware training: every split threshold is an exact uint8 level)
  Phase 1  (optional) mutual-information feature ranking (as before)
  Phase 2  multi-class gradient boosting of depth-limited trees on the grid inputs, class weights (n_max/n_c)^beta
  Phase 3  pruning by the minimum-loss-reduction rule (gamma) during growth, budget R rounds
  Phase 4  int8 leaf quantization with one float32 scale per tree
  Compact format: header + per-class float32 base margins; per tree float32 scale + uint16 node count;
  internal node = uint8 feature + uint8 threshold level + uint16 right offset; leaf = 0xFF + int8 value.
"""
import json
import numpy as np
import xgboost as xgb


def to_grid(X):
    return np.round(np.clip(X, 0, 1) * 255).astype(np.float32)


def class_weights(y, C, beta):
    cnt = np.bincount(y, minlength=C).astype(float)
    return ((cnt.max() / np.maximum(cnt, 1)) ** beta)[y]


def train(U, y, C, seed, depth=4, eta=0.3, rounds=100, beta=0.25, gamma=0.0, nthread=2, subsample=0.8, colsample=0.8, grow="depthwise", leaves=0, lam=1.0):
    p = dict(objective="multi:softprob", num_class=C, max_depth=depth, eta=eta, tree_method="hist", max_bin=256,
             subsample=subsample, colsample_bytree=colsample, gamma=gamma, nthread=nthread, seed=seed, grow_policy=grow, reg_lambda=lam)
    if grow == "lossguide":
        p.update(max_depth=0, max_leaves=leaves)
    w = class_weights(y, C, beta) if beta else None
    return xgb.train(p, xgb.DMatrix(U, label=y, weight=w), rounds)


# ------------------------------------------------------------------ conversion to compact arrays
def _parse(node, out):
    i = len(out["feat"])
    for k in out: out[k].append(0)
    if "leaf" in node:
        out["feat"][i] = -1; out["val"][i] = node["leaf"]; out["left"][i] = out["right"][i] = -1
        return i
    out["feat"][i] = int(node["split"].lstrip("f")) if isinstance(node["split"], str) else int(node["split"])
    out["thr"][i] = float(node["split_condition"])
    kids = {c["nodeid"]: c for c in node["children"]}
    l = _parse(kids[node["yes"]], out); r = _parse(kids[node["no"]], out)
    out["left"][i], out["right"][i] = l, r
    return i


class Compact:
    """Boosted ensemble in the deployable form. grid=True: thresholds are uint8 levels (x_level <= lvl goes left)."""

    def __init__(self, bst, C, grid=True, leaf_bits=8, Xref=None):
        self.C, self.grid, self.leaf_bits = C, grid, leaf_bits
        self.trees = []
        for k, s in enumerate(bst.get_dump(dump_format="json")):
            o = dict(feat=[], thr=[], left=[], right=[], val=[])
            _parse(json.loads(s), o)
            t = {a: np.array(b) for a, b in o.items()}
            t["feat"] = t["feat"].astype(np.int64); t["left"] = t["left"].astype(np.int64); t["right"] = t["right"].astype(np.int64)
            if grid:  # x < c  <=>  x <= ceil(c) - 1 for integer x
                t["lvl"] = np.clip(np.ceil(t["thr"]) - 1, -1, 255)
            leaf = t["feat"] < 0
            sc = np.abs(t["val"][leaf]).max() / 127 if leaf.any() and np.abs(t["val"][leaf]).max() > 0 else 1.0
            t["scale"] = sc
            if leaf_bits == 8:
                t["val"] = np.where(leaf, np.round(t["val"] / sc) * sc, 0.0)
            t["cls"] = k % C
            self.trees.append(t)
        # base margins: recovered from the library's margins minus the sum of (unquantized) tree outputs
        self.base = np.zeros(C)
        if Xref is not None:
            m = bst.predict(xgb.DMatrix(Xref[:200]), output_margin=True)
            raw = Compact(bst, C, grid, leaf_bits=None)
            self.base = (m - raw._sum(Xref[:200])).mean(0)

    def _route(self, t, X):
        node = np.zeros(len(X), dtype=np.int64)
        act = np.where(t["feat"][node] >= 0)[0]
        while len(act):
            n = node[act]
            x = X[act, t["feat"][n]]
            go_left = (x <= t["lvl"][n]) if self.grid else (x.astype(np.float32) < t["thr"][n].astype(np.float32))
            node[act] = np.where(go_left, t["left"][n], t["right"][n])
            act = act[t["feat"][node[act]] >= 0]
        return node

    def _sum(self, X):
        S = np.zeros((len(X), self.C))
        for t in self.trees:
            S[:, t["cls"]] += t["val"][self._route(t, X)]
        return S

    def scores(self, X):
        return self._sum(X) + self.base

    def predict(self, X):
        return self.scores(X).argmax(1)

    def n_nodes(self):
        return int(sum(len(t["feat"]) for t in self.trees))

    def serialize(self):
        tb = 1 if self.grid else 4
        lb = 1 if self.leaf_bits == 8 else 4
        chunks = [bytes([self.C, 1 if self.grid else 0, lb]), np.uint16(len(self.trees)).tobytes(), self.base.astype(np.float32).tobytes()]
        for t in self.trees:
            order, st = [], [0]
            while st:
                n = st.pop(); order.append(n)
                if t["feat"][n] >= 0: st += [t["right"][n], t["left"][n]]
            pos = {n: i for i, n in enumerate(order)}
            buf = [np.float32(t["scale"]).tobytes(), np.uint16(len(order)).tobytes()]
            for n in order:
                if t["feat"][n] < 0:
                    v = t["val"][n]
                    buf.append(b"\xff" + (np.int8(int(round(v / t["scale"]))).tobytes() if lb == 1 else np.float32(v).tobytes()))
                else:
                    thr = np.int16(int(t["lvl"][n])).tobytes()[:1] if self.grid else np.float32(t["thr"][n]).tobytes()
                    if self.grid:
                        thr = np.uint8(int(t["lvl"][n]) & 0xFF).tobytes() if t["lvl"][n] >= 0 else b"\x00"
                    buf.append(np.uint8(t["feat"][n]).tobytes() + thr + np.uint16(pos[t["right"][n]]).tobytes())
            chunks.append(b"".join(buf))
        return b"".join(chunks)

    def size_bytes(self):
        return len(self.serialize())
