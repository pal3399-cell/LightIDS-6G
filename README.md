# Datasets

The datasets are not included in this repository. Download them from their original sources and place them as follows.

## NSL-KDD → `data/nslkdd/`

Download from https://www.unb.ca/cic/datasets/nsl.html and copy the two files

```
data/nslkdd/KDDTrain+.txt
data/nslkdd/KDDTest+.txt
```

The loader (`src/datasets.py`) pools both files, maps the attack types to the five categories Normal, DoS, Probe, R2L and U2R, and the experiment scripts then draw five stratified 80/20 splits (seeds 0 to 4).

## IoT-23 → `data/iot23/`

The experiments use a cleaned flow-level copy of IoT-23 (Garcia, Parmisano and Erquiaga, Stratosphere Laboratory, DOI 10.5281/zenodo.4743746) in Parquet format:

```
data/iot23/iot23_clean.parquet
```

The cleaned file was taken from the public repository github.com/arpangl/IoT2026 (`lab3/data/iot23_clean.parquet`; the cleaning steps are described in its `CLEANING.md`). The label is the malware family (Benign, PortScan, DDoS, C&C, Okiru, Attack, FileDownload), and the features are the 54 numeric and one-hot columns.
