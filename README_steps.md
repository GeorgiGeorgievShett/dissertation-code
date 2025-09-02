
# Quick steps to get from raw CSVs → clean data

1) Put one CSV per bank into a folder, e.g. `./data/raw/`. Your columns should match:
   - A: reviewId
   - B: username (will be dropped for privacy)
   - D: content (review text)
   - E: score (1–5)
   - I: developer response (optional)
   - J: developer response date (optional)

2) Run the cleaner:
```bash
python prep_clean.py --raw_dir ./data/raw --out_dir ./data/clean --dedup exact
```

Outputs:
- `./data/clean/reviews_clean.csv` (+ parquet if available)
- `./data/clean/dev_responses.csv` (for communication scorecard)

3) For manual coding:
- Open `annotation_template.csv`, copy in selected rows from `reviews_clean.csv` (or use a tool), and fill 0/1 flags and polarities (neg/neu/pos).
- For the developer response rubric, annotate `scorecard_template.csv` using the five 0–2 dimensions.

All usernames are omitted. PII in texts is automatically redacted (emails, phones, sort codes, 8‑digit account numbers, GB IBANs).
