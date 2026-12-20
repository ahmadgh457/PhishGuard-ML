# Dataset provenance

**PhiUSIIL Phishing URL (Website)** — Prasad & Chandra (2024), UCI
Machine Learning Repository, dataset 967, CC BY 4.0.

- Source page: https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset
- Source ZIP: https://archive.ics.uci.edu/static/public/967/phiusiil%2Bphishing%2Burl%2Bdataset.zip
- Associated article DOI: https://doi.org/10.1016/j.cose.2023.103545
- License: https://creativecommons.org/licenses/by/4.0/

The original full CSV is not bundled because it contains real potentially
malicious URLs. The stable source link satisfies the original-data-or-link
requirement. Never visit URLs in the research dataset. The code downloads only
the repository's archive and extracts text locally.

`features.csv.gz` is the reproducible derived 24,000-row dataset. It has 44
offline lexical features from lowercased hostnames after removing a leading www. and trailing dots, plus anonymized row/host
hashes, partition ID, and binary label. The source label is inverted: **1 is
phishing; 0 is legitimate**. The full data are deduplicated and conflicting
exact URL labels removed before fixed stratified subsampling and hostname-group
splitting. The supplied hashes are pseudonymous rather than guaranteed
anonymization; no raw URL string is provided. The artifact contains no URL list.
The 44 feature definitions are in `data_dictionary.csv`.
`audit.json` documents record counts, split counts, training-side missing-value
and IQR flags. Source checksums are enforced by the acquisition code.

Recreate:
```bash
python -m phishguard.prepare
```

If you already downloaded the source CSV:
```bash
python -m phishguard.prepare --raw-csv "path/to/PhiUSIIL_Phishing_URL_Dataset.csv"
```
