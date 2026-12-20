"""Build a deterministic, anonymized 24,000-row feature dataset from UCI."""
import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from .config import DATA, SOURCE_URL, SOURCE_SHA256, SOURCE_CSV_SHA256, SAMPLE_SIZE, SEED
from .features import FEATURES, FEATURE_DESCRIPTIONS, extract_features, group_host

def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def download():
    raw_dir = DATA / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "uci_source.zip"
    csv = raw_dir / "PhiUSIIL_Phishing_URL_Dataset.csv"
    if not csv.exists():
        if not archive.exists():
            print("Downloading UCI research dataset (no website URLs are opened)...")
            urllib.request.urlretrieve(SOURCE_URL, archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SOURCE_SHA256:
            raise ValueError("Source archive checksum mismatch.")
        with zipfile.ZipFile(archive) as z:
            csv.write_bytes(z.read("PhiUSIIL_Phishing_URL_Dataset.csv"))
    return csv

def main(raw_csv=None):
    DATA.mkdir(exist_ok=True)
    raw_csv = Path(raw_csv) if raw_csv else download()
    sha = hashlib.sha256(raw_csv.read_bytes()).hexdigest()
    if sha != SOURCE_CSV_SHA256:
        raise ValueError("Unexpected CSV version; verify the source before use.")
    raw = pd.read_csv(raw_csv, usecols=["URL", "label"], keep_default_na=True)
    original_counts = raw["label"].value_counts().sort_index().to_dict()
    missing_rows = int(raw.isna().any(axis=1).sum())
    raw = raw.dropna(subset=["URL", "label"]).copy()
    raw["URL"] = raw["URL"].str.strip()
    raw = raw[raw.URL.ne("")]
    dups = int(raw.URL.duplicated().sum())
    conflicts = raw.groupby("URL")["label"].nunique()
    conflicting_urls = conflicts[conflicts > 1].index
    raw = raw[~raw.URL.isin(conflicting_urls)].drop_duplicates("URL")
    # Stratified sampling is independent of model outcomes and keeps runtime manageable.
    sample, _ = train_test_split(raw, train_size=SAMPLE_SIZE, stratify=raw.label, random_state=SEED)
    rows = []
    for url, source_label in sample.itertuples(index=False, name=None):
        try:
            g = group_host(url)
            features = extract_features(url)
        except (ValueError, TypeError, UnicodeError):
            continue
        rows.append({"sample_id":digest(url), "group":digest(g), **features,
                     "label":int(source_label == 0)})
    dataset = pd.DataFrame(rows)
    if len(dataset) < 2000:
        raise RuntimeError("Too few valid records.")
    y = dataset.label
    # 5 group-stratified folds: fold 0 test, fold 1 validation, folds 2–4 train.
    dataset["split"] = "train"
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for i, (_, idx) in enumerate(sgkf.split(dataset[FEATURES], y, dataset.group)):
        if i < 2:
            dataset.loc[idx, "split"] = "test" if i == 0 else "validation"
    groups = {s:set(dataset.loc[dataset.split==s,"group"]) for s in ["train","validation","test"]}
    assert not any(groups[a]&groups[b] for a,b in [("train","validation"),("train","test"),("validation","test")])
    dataset = dataset.sort_values("sample_id").reset_index(drop=True)
    dataset.to_csv(DATA/"features.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    train = dataset[dataset.split.eq("train")][FEATURES]
    q1, q3 = train.quantile(.25), train.quantile(.75)
    iqr = q3-q1
    outside = ((train < q1-1.5*iqr) | (train > q3+1.5*iqr)).sum()
    audit = {
        "source":"Prasad and Chandra (2024), PhiUSIIL Phishing URL (Website), UCI, CC BY 4.0",
        "source_url":SOURCE_URL,"source_csv_sha256":sha,
        "original_records":int(len(pd.read_csv(raw_csv,usecols=["label"]))),
        "source_label_counts":{str(k):int(v) for k,v in original_counts.items()},
        "missing_url_or_label_rows":missing_rows,"duplicate_url_rows":dups,
        "conflicting_unique_urls_removed":int(len(conflicting_urls)),
        "clean_source_records":int(len(raw)),
        "requested_sample":SAMPLE_SIZE,"invalid_sample_urls_removed":SAMPLE_SIZE-len(dataset),
        "sample_records":int(len(dataset)),"features":len(FEATURES),"seed":SEED,
        "split_counts":{s:{str(k):int(v) for k,v in d.label.value_counts().sort_index().items()}
                        for s,d in dataset.groupby("split")},
        "train_missing_by_feature":{k:int(v) for k,v in train.isna().sum().items()},
        "train_iqr_flag_counts":{k:int(v) for k,v in outside.items()},
        "group_overlap":0,"group_definition":"normalized hostname, stripping www.; not registered-domain grouping"
    }
    (DATA/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    pd.DataFrame([{"column":k,"meaning":v,"role":"numeric input"} for k,v in FEATURE_DESCRIPTIONS.items()]
        + [{"column":"label","meaning":"1 = phishing, 0 = legitimate (inverted UCI label)","role":"target"},
           {"column":"group","meaning":"SHA-256 of normalized hostname; used only to separate groups","role":"split only"},
           {"column":"sample_id","meaning":"SHA-256 of URL; never used as model input","role":"identifier"},
           {"column":"split","meaning":"fixed train, validation or test partition","role":"split only"}]
        ).to_csv(DATA/"data_dictionary.csv",index=False)
    print(json.dumps(audit,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--raw-csv",help="Optional local UCI source CSV; checksum verified.")
    main(p.parse_args().raw_csv)
