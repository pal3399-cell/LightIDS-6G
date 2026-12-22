"""LSTM baseline with early stopping on a validation split of the training partition.
Each of the d features is one time step (scalar input). Hidden size 64, Adam (lr 1e-3), batch 512,
at most 40 epochs, patience 4 on validation accuracy; the best epoch is restored.
Training partitions larger than 150,000 records are reduced to a stratified subsample of 120,000.
Usage: python3 -I lstm_baseline.py <dataset> <data_dir> <settings_json> <out_dir> <seed>"""
import os
import sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import lightids as L
from datasets import LOADERS

ds, ddir, sfile, odir, SEED = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
S = json.load(open(sfile)); t0 = time.time()
torch.set_num_threads(1); torch.manual_seed(SEED)
X, y, names, cat = LOADERS[ds](ddir); C = len(names)
Xtr_raw, Xte_raw, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
pp = L.Preprocessor(cat, S["scaling"]); Xtr, Xte = pp.fit_transform(Xtr_raw), pp.transform(Xte_raw)
n_full = len(Xtr)
if len(Xtr) > 150000:
    Xtr, _, ytr, _ = train_test_split(Xtr, ytr, train_size=120000, stratify=ytr, random_state=SEED)
Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.1, stratify=ytr, random_state=SEED + 1000)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.lstm = torch.nn.LSTM(1, 64, batch_first=True); self.fc = torch.nn.Linear(64, C)

    def forward(self, x):
        _, (h, _) = self.lstm(x.unsqueeze(-1)); return self.fc(h[-1])


def predict(net, A):
    with torch.no_grad():
        return torch.cat([net(torch.tensor(A[i:i + 4096], dtype=torch.float32)).argmax(1) for i in range(0, len(A), 4096)]).numpy()


net = Net(); opt = torch.optim.Adam(net.parameters(), 1e-3)
At, yt = torch.tensor(Xf, dtype=torch.float32), torch.tensor(yf)
g = torch.Generator().manual_seed(SEED)
best, best_state, bad, hist = -1, None, 0, []
for ep in range(40):
    net.train(); perm = torch.randperm(len(At), generator=g)
    for i in range(0, len(At), 512):
        b = perm[i:i + 512]; opt.zero_grad()
        torch.nn.functional.cross_entropy(net(At[b]), yt[b]).backward(); opt.step()
    net.eval(); va = float((predict(net, Xv) == yv).mean()); hist.append(va)
    print(ep, round(va * 100, 2), round(time.time() - t0), flush=True)
    if va > best:
        best, bad = va, 0; best_state = {k: v.clone() for k, v in net.state_dict().items()}
    else:
        bad += 1
        if bad >= 4:
            break
net.load_state_dict(best_state); net.eval()
pred = predict(net, Xte)
p, r, f, _ = precision_recall_fscore_support(yte, pred, average="weighted", zero_division=0)
R = dict(seed=SEED, lstm=dict(acc=float(accuracy_score(yte, pred)), prec=float(p), rec=float(r), f1=float(f)), val_hist=hist,
         train_n=int(len(Xtr)), train_full=int(n_full), best_epoch=int(np.argmax(hist)), params=int(sum(v.numel() for v in net.parameters())), time=time.time() - t0)
json.dump(R, open(f"{odir}/{ds}_lstm_s{SEED}.json", "w"))
print("test acc", R["lstm"]["acc"], "best epoch", R["best_epoch"], flush=True)
