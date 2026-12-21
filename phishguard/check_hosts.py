"""Post-selection checks against the verified UCI CSV, using offline text only."""
import argparse
import hashlib
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from .preprocess import make_pipeline

from .config import ARTIFACTS, DATA, RESULTS, SEED, SOURCE_CSV_SHA256
from .evaluate import metrics, score
from .features import FEATURES, extract_features, group_host
from .prepare import digest, download


def main(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_CSV_SHA256:
        raise ValueError("Unexpected UCI source file.")
    raw = pd.read_csv(path, usecols=["URL", "label"]).dropna()
    raw["URL"] = raw.URL.str.strip()
    raw = raw[raw.groupby("URL").label.transform("nunique") == 1].drop_duplicates("URL")
    sample = pd.read_csv(DATA / "features.csv.gz")
    bundle = joblib.load(ARTIFACTS / "model.joblib")
    model, threshold = bundle["pipeline"], bundle["threshold"]
    validation = sample[(sample.split == "validation") & (sample.label == 0)]
    original = raw[raw.URL.map(digest).isin(validation.sample_id)].URL
    assert len(original) == len(validation)
    baseline = pd.DataFrame([extract_features(u) for u in original])
    baseline_scores = score(model, baseline)
    records = []
    for suffix in ["", "/", "/about"]:
        frame = pd.DataFrame([extract_features(u + suffix) for u in original])
        pd.testing.assert_frame_equal(baseline, frame)
        scores = score(model, frame)
        records.append(dict(variant=suffix or "original", n=len(frame),
                            changed_scores=int((scores != baseline_scores).sum()),
                            false_alarms=int((scores >= threshold).sum())))
    pd.DataFrame(records).to_csv(RESULTS / "path_check.csv", index=False)

    # Skip the first 4,800 additional hosts used to evaluate version one.
    seen = set(sample.group)
    rows = []
    skipped = 0
    for url, label in raw.sample(frac=1, random_state=SEED).itertuples(index=False, name=None):
        try:
            key = digest(group_host(url))
        except ValueError:
            continue
        if key in seen:
            continue
        seen.add(key)
        if skipped < 4800:
            skipped += 1
            continue
        rows.append(dict(**extract_features(url), label=int(label == 0)))
        if len(rows) == 4800:
            break
    fresh = pd.DataFrame(rows)
    result = metrics(fresh.label, score(model, fresh[FEATURES]), threshold)
    assert len(fresh) == 4800
    results = [dict(version="expanded", **result)]
    # Reconstruct the previous frozen configuration on the same training rows.
    original_columns = FEATURES[:16]
    train = sample[sample.split == "train"]
    forest = RandomForestClassifier(n_estimators=60, max_depth=14, min_samples_leaf=2,
                                    random_state=SEED, n_jobs=1)
    previous = make_pipeline(forest).fit(train[original_columns], train.label)
    old_scores = score(previous, fresh[original_columns])
    results.append(dict(version="original", **metrics(fresh.label, old_scores, 0.43)))
    pd.DataFrame(results).to_csv(RESULTS / "additional_hosts.csv", index=False)
    print(records, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-csv", type=Path)
    args = parser.parse_args()
    main(args.raw_csv or download())
