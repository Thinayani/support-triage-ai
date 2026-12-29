"""Pipeline step 2 - training (SageMaker scikit-learn training container or local).

TF-IDF + Logistic Regression. The approach is adapted from the author's earlier
IMDb sentiment project (see README "Reused code"), extended to multi-class
ticket routing with class balancing and a metadata file for traceability.

SageMaker passes hyperparameters as CLI args and data/model locations through
SM_CHANNEL_* / SM_MODEL_DIR environment variables; local runs pass flags.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline


def build_model(max_features: int, ngram_max: int, c: float, min_df: int) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=(1, ngram_max),
                                  min_df=min_df, sublinear_tf=True)),
        ("clf", LogisticRegression(C=c, max_iter=2000, class_weight="balanced")),
    ])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max-features", type=int, default=20000)
    p.add_argument("--ngram-max", type=int, default=2)
    p.add_argument("--c", type=float, default=4.0)
    p.add_argument("--min-df", type=int, default=2)
    p.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    p.add_argument("--validation-dir",
                   default=os.environ.get("SM_CHANNEL_VALIDATION", "/opt/ml/input/data/validation"))
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    p.add_argument("--git-sha", default=os.environ.get("GIT_SHA", "local"))
    args = p.parse_args()

    train = pd.read_csv(Path(args.train_dir) / "train.csv")
    model = build_model(args.max_features, args.ngram_max, args.c, args.min_df)
    t0 = time.time()
    model.fit(train["text"], train["label"])
    fit_seconds = round(time.time() - t0, 2)

    val_f1 = None
    val_path = Path(args.validation_dir) / "validation.csv"
    if val_path.exists():
        val = pd.read_csv(val_path)
        val_f1 = float(f1_score(val["label"], model.predict(val["text"]), average="macro"))
        # Printed in a regex-friendly form so SageMaker metric_definitions can capture it.
        print(f"validation:macro_f1={val_f1:.4f}")

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")
    metadata = {
        "model_type": "tfidf_logreg",
        "labels": sorted(model.classes_.tolist()),
        "hyperparameters": {"max_features": args.max_features, "ngram_max": args.ngram_max,
                            "c": args.c, "min_df": args.min_df},
        "sklearn_version": sklearn.__version__,
        "train_rows": len(train), "fit_seconds": fit_seconds,
        "validation_macro_f1": val_f1, "git_sha": args.git_sha,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
