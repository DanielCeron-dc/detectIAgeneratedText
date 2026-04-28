"""
Inference: load trained ensemble and produce submission.csv with columns [id, generated].

Usage:
    python scripts/03_infer.py --test data/test_essays.csv
    python scripts/03_infer.py --text "An essay to classify..."
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "ensemble.joblib"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)


def load_bundle():
    if not MODELS.exists():
        sys.exit(f"Model file not found: {MODELS}\nRun scripts/02_train.py first.")
    return joblib.load(MODELS)


def predict(bundle, texts):
    Xw = bundle["word_vec"].transform(texts)
    Xc = bundle["char_vec"].transform(texts)
    X = hstack([Xw, Xc]).tocsr()
    w = bundle["weights"]
    p_sgd = 1 / (1 + np.exp(-bundle["sgd"].decision_function(X)))
    p_mnb = bundle["mnb"].predict_proba(X)[:, 1]
    p_lgb = bundle["lgb"].predict_proba(X)[:, 1]
    return w["sgd"] * p_sgd + w["mnb"] * p_mnb + w["lgb"] * p_lgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", help="Path to test CSV with columns [id, text]")
    ap.add_argument("--text", help="Single text to classify (prints probability)")
    ap.add_argument("--out", default=str(OUTPUTS / "submission.csv"))
    args = ap.parse_args()

    bundle = load_bundle()
    print(f"Loaded model. CV mean AUC during training: {bundle.get('cv_mean_auc', 'n/a'):.5f}")

    if args.text:
        prob = float(predict(bundle, [args.text])[0])
        print(f"\nP(AI-generated) = {prob:.4f}")
        return

    if not args.test:
        sys.exit("Pass --test PATH or --text STRING")

    df = pd.read_csv(args.test)
    if "text" not in df.columns:
        sys.exit(f"Test CSV must contain a 'text' column. Found: {list(df.columns)}")
    if "id" not in df.columns:
        df["id"] = np.arange(len(df))

    preds = predict(bundle, df["text"].astype(str).values)
    sub = pd.DataFrame({"id": df["id"].values, "generated": preds})
    sub.to_csv(args.out, index=False)
    print(f"Wrote {args.out}  ({len(sub)} rows)")
    print(sub.head())


if __name__ == "__main__":
    main()
