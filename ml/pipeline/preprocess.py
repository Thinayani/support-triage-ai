"""Pipeline step 1 - preprocessing (runs as a SageMaker Processing job or locally).

Reads the raw ticket CSV, validates the schema, normalises/masks text,
de-duplicates, and writes stratified train/validation/test splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from text_normalize import ticket_text  # noqa: E402

REQUIRED_COLUMNS = {"ticket_id", "subject", "body", "queue"}
ALLOWED_QUEUES = {"billing", "technical", "account_access", "fraud_security", "delivery"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", default="/opt/ml/processing/input")
    p.add_argument("--output-dir", default="/opt/ml/processing")
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    csvs = sorted(Path(args.input_dir).glob("*.csv"))
    if not csvs:
        raise SystemExit(f"No CSV files found in {args.input_dir}")
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise SystemExit(f"Input schema invalid, missing columns: {sorted(missing)}")
    unknown = set(df["queue"].unique()) - ALLOWED_QUEUES
    if unknown:
        raise SystemExit(f"Unknown queue labels in input: {sorted(unknown)}")

    df["text"] = [ticket_text(s, b) for s, b in zip(df["subject"], df["body"])]
    before = len(df)
    df = df[df["text"].str.len() > 10].drop_duplicates(subset=["text"])
    data = df[["text", "queue"]].rename(columns={"queue": "label"})

    train_val, test = train_test_split(data, test_size=args.test_size, stratify=data["label"],
                                       random_state=args.seed)
    rel_val = args.val_size / (1 - args.test_size)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val["label"],
                                  random_state=args.seed)

    out = Path(args.output_dir)
    for name, frame in (("train", train), ("validation", val), ("test", test)):
        (out / name).mkdir(parents=True, exist_ok=True)
        frame.to_csv(out / name / f"{name}.csv", index=False)

    digest = hashlib.sha256(pd.util.hash_pandas_object(data, index=False).values.tobytes()).hexdigest()
    summary = {
        "rows_in": before, "rows_after_cleaning": len(data),
        "train": len(train), "validation": len(val), "test": len(test),
        "class_counts": data["label"].value_counts().to_dict(), "data_sha256": digest,
    }
    (out / "train" / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
