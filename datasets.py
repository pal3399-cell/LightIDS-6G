"""Dataset loaders. Each returns (X DataFrame, y int array, class names, categorical column names)."""
import pandas as pd, numpy as np, glob, os

for _d in ("runs/v2/models", "runs/final/models", "runs/cond", "runs/loco"):  # output folders used by the experiment scripts
    os.makedirs(_d, exist_ok=True)

NSL_CAT = {"normal": 0}
for a in "back land neptune pod smurf teardrop apache2 mailbomb processtable udpstorm".split(): NSL_CAT[a] = 1
for a in "ipsweep nmap portsweep satan mscan saint".split(): NSL_CAT[a] = 2
for a in ("ftp_write guess_passwd imap multihop phf spy warezclient warezmaster named sendmail snmpgetattack "
          "snmpguess worm xlock xsnoop").split(): NSL_CAT[a] = 3
for a in "buffer_overflow loadmodule perl rootkit ps sqlattack xterm httptunnel".split(): NSL_CAT[a] = 4


def load_nslkdd(d):
    cols = [f"f{i}" for i in range(41)] + ["label", "difficulty"]
    df = pd.concat([pd.read_csv(os.path.join(d, f), header=None, names=cols) for f in ("KDDTrain+.txt", "KDDTest+.txt")], ignore_index=True)
    y = df["label"].map(NSL_CAT)
    assert y.notna().all(), df["label"][y.isna()].unique()
    return df[cols[:41]], y.astype(int).values, ["Normal", "DoS", "Probe", "R2L", "U2R"], ["f1", "f2", "f3"]


IOT23_CLASSES = ["Benign", "PortScan", "DDoS", "C&C", "Okiru", "Attack", "FileDownload"]


def load_iot23(d):
    """Cleaned third-party copy of IoT-23 (github.com/arpangl/IoT2026, lab3/data/iot23_clean.parquet; see CLEANING.md).
    Label: malware family (multi-class, Benign = 0). Features: the 54 numeric and one-hot columns."""
    df = pd.read_parquet(os.path.join(d, "iot23_clean.parquet"))
    meta = ["scenario", "malware", "detailed_label", "family", "is_attack"]
    feats = [c for c in df.columns if c not in meta]
    y = df["family"].astype(str).map({c: i for i, c in enumerate(IOT23_CLASSES)})
    assert y.notna().all(), df["family"][y.isna()].unique()
    assert ((y == 0) == (df["is_attack"] == 0)).all()
    return df[feats].astype(float), y.astype(int).values, list(IOT23_CLASSES), []


LOADERS = {"nslkdd": load_nslkdd, "iot23": load_iot23}
