"""Holm-adjusted p-values for the paired tests written by agg_v2.py (one family per proposed configuration).
The ablation variants and the comparison between the two proposed configurations are left out of the family.
The adjusted values depend on which reference methods are present in runs/v2/<dataset>_agg.json.
Usage: python holm.py <dataset>"""
import json
import sys


def holm(p):
    order = sorted(range(len(p)), key=lambda i: p[i])
    adj, prev = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = prev
    return adj


if __name__ == "__main__":
    ds = sys.argv[1]
    T = json.load(open(f"runs/v2/{ds}_agg.json"))["tests"]
    for prop, tests in T.items():
        fam = [(n, t["acc"]) for n, t in tests.items() if not n.startswith("v2") and t["acc"]["p"] == t["acc"]["p"]]
        print(f"{prop}: family of {len(fam)} reference methods")
        for (n, a), q in sorted(zip(fam, holm([a["p"] for _, a in fam])), key=lambda r: r[1]):
            print(f"  {n:28s} diff {100 * a['diff']:+.3f} pp   p {a['p']:.4f}   Holm p {q:.4f}")
