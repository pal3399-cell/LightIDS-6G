"""Global leaf refinement: the tree structure of a trained boosted model is kept, and all leaf values are re-optimized jointly by
L2-regularized (toward the boosted values) weighted cross-entropy with full-batch L-BFGS.
mode 'scalar': each leaf keeps one value for its own class (same size as the boosted model).
mode 'vector': each leaf receives one value per class (C values per leaf)."""
import numpy as np, torch, xgboost as xgb


def leaf_index(bst, U):
    """Leaf ids of every tree (from the model itself, so leaves without training samples in U keep their own slot)."""
    import json as _j
    L = bst.predict(xgb.DMatrix(U), pred_leaf=True).astype(np.int64)  # n x K node ids
    offs, maps, off = [], [], 0
    for d in bst.get_dump(dump_format="json"):
        ids, st = [], [_j.loads(d)]
        while st:
            n = st.pop()
            if "leaf" in n: ids.append(n["nodeid"])
            else: st += n["children"]
        m = {v: i for i, v in enumerate(sorted(ids))}; maps.append(m); offs.append(off); off += len(m)
    return L, maps, offs, off


def encode(L, maps, offs):
    out = np.zeros_like(L)
    for k, m in enumerate(maps):
        col = L[:, k]; out[:, k] = offs[k] + np.array([m.get(v, -1) for v in col]) if len(col) < 10 else offs[k] + np.vectorize(lambda v: m.get(v, -1), otypes=[np.int64])(col)
    return out


def refine(bst, U, y, C, w=None, lam=1.0, mode="scalar", iters=60, max_n=150000, seed=0):
    if len(y) > max_n:  # memory: refine on a stratified subsample of the training data
        from sklearn.model_selection import train_test_split
        sel, _ = train_test_split(np.arange(len(y)), train_size=max_n, stratify=y, random_state=seed)
        U, y = U[sel], y[sel]; w = None if w is None else w[sel]
    L, maps, offs, nleaf = leaf_index(bst, U)
    K = L.shape[1]
    idx = torch.tensor(encode(L, maps, offs).astype(np.int32)).long()
    base_m = torch.tensor(bst.predict(xgb.DMatrix(U), output_margin=True).reshape(len(y), C), dtype=torch.float64)
    # initial leaf values: reconstruct from the dump-free margins via per-tree leaf values
    leaf_init = np.zeros(nleaf)
    for k in range(K):
        vals = bst[k // C: k // C + 1].predict(xgb.DMatrix(U[:1]), output_margin=True)  # unused; values taken from trees below
    import json as _j
    dumps = bst.get_dump(dump_format="json")
    for k, d in enumerate(dumps):
        stack = [_j.loads(d)]
        while stack:
            n = stack.pop()
            if "leaf" in n:
                if n["nodeid"] in maps[k]: leaf_init[offs[k] + maps[k][n["nodeid"]]] = n["leaf"]
            else: stack += n["children"]
    cls = torch.tensor([k % C for k in range(K)])
    init = torch.tensor(leaf_init)
    tree_sum = torch.zeros(len(y), C, dtype=torch.float64)
    tree_sum.index_add_(1, cls, init[idx]) if False else None
    S0 = torch.zeros(len(y), C, dtype=torch.float64)
    for c in range(C):
        S0[:, c] = init[idx[:, cls == c]].sum(1)
    bias = (base_m - S0).mean(0)
    yt = torch.tensor(y); wt = torch.tensor(w if w is not None else np.ones(len(y)), dtype=torch.float64)
    if mode == "scalar":
        v = init.clone().requires_grad_(True); v0 = init.clone()
    else:
        V0 = torch.zeros(nleaf, C, dtype=torch.float64)
        for k in range(K): V0[offs[k]: offs[k] + len(maps[k]), k % C] = init[offs[k]: offs[k] + len(maps[k])]
        v = V0.clone().requires_grad_(True); v0 = V0.clone()
    opt = torch.optim.LBFGS([v], lr=1, max_iter=iters, line_search_fn="strong_wolfe")
    def scores(vv, I):
        if mode == "scalar":
            S = torch.zeros(I.shape[0], C, dtype=torch.float64)
            for c in range(C): S[:, c] = vv[I[:, cls == c]].sum(1)
        else:
            S = vv[I].sum(1)
        return S + bias
    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.cross_entropy(scores(v, idx), yt, reduction="none") * wt).sum() / wt.sum() + lam / len(y) * ((v - v0) ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    vv = v.detach()
    if mode == "scalar":  # int8 storage with one scale per tree (as in the compact format)
        q = vv.clone()
        for k in range(K):
            seg = slice(offs[k], offs[k] + len(maps[k])); sc = q[seg].abs().max() / 127 if q[seg].abs().max() > 0 else 1.0
            q[seg] = torch.round(q[seg] / sc) * sc
        vv = q
    def predict(Unew):
        Ln = bst.predict(xgb.DMatrix(Unew), pred_leaf=True).astype(np.int64)
        In = torch.tensor(encode(Ln, maps, offs))
        return scores(vv, In).numpy()
    return predict, nleaf
