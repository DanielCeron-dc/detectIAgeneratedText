"""
Lean version: smaller TF-IDF, fewer LGB rounds, 3 folds.
Target runtime on Mac CPU: ~6-10 min. Trades a small AUC for big speedup.

Run with `python -u` so prints flush in real time.
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
import lightgbm as lgb

# Force line-buffered stdout in case the script is invoked without -u.
sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "train_v2_drcat_02.csv"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
MODELS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

SEED = 42
N_SPLITS = 3
W_SGD, W_MNB, W_LGB = 0.30, 0.45, 0.25


def build_vectorizers():
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=3,
        max_df=0.95,
        max_features=50_000,
        strip_accents="unicode",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        sublinear_tf=True,
        min_df=3,
        max_df=0.95,
        max_features=80_000,
    )
    return word_vec, char_vec


def fit_lgb(X, y, X_val=None, y_val=None):
    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.08,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.7,
        objective="binary",
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    if X_val is not None:
        model.fit(
            X, y,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
    else:
        model.fit(X, y)
    return model


def main():
    print("Loading data...", flush=True)
    df = pd.read_csv(DATA)
    print(f"  rows={len(df)}  human={int((df.label==0).sum())}  ai={int((df.label==1).sum())}", flush=True)

    X_text = df["text"].astype(str).values
    y = df["label"].astype(int).values

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(df))
    fold_aucs = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_text, y), start=1):
        t0 = time.time()
        print(f"\n--- Fold {fold}/{N_SPLITS} ---", flush=True)
        X_tr_text, X_va_text = X_text[tr_idx], X_text[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        word_vec, char_vec = build_vectorizers()
        Xw_tr = word_vec.fit_transform(X_tr_text)
        Xw_va = word_vec.transform(X_va_text)
        Xc_tr = char_vec.fit_transform(X_tr_text)
        Xc_va = char_vec.transform(X_va_text)
        X_tr = hstack([Xw_tr, Xc_tr]).tocsr()
        X_va = hstack([Xw_va, Xc_va]).tocsr()
        print(f"  vectorized: word={Xw_tr.shape[1]} char={Xc_tr.shape[1]} total={X_tr.shape[1]}  ({time.time()-t0:.1f}s)", flush=True)

        t1 = time.time()
        sgd = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=15, random_state=SEED, n_jobs=-1)
        sgd.fit(X_tr, y_tr)
        p_sgd = 1 / (1 + np.exp(-sgd.decision_function(X_va)))
        print(f"  SGD AUC={roc_auc_score(y_va, p_sgd):.5f}  ({time.time()-t1:.1f}s)", flush=True)

        t2 = time.time()
        mnb = MultinomialNB(alpha=0.02)
        mnb.fit(X_tr, y_tr)
        p_mnb = mnb.predict_proba(X_va)[:, 1]
        print(f"  MNB AUC={roc_auc_score(y_va, p_mnb):.5f}  ({time.time()-t2:.1f}s)", flush=True)

        t3 = time.time()
        lgbm = fit_lgb(X_tr, y_tr, X_va, y_va)
        p_lgb = lgbm.predict_proba(X_va)[:, 1]
        print(f"  LGB AUC={roc_auc_score(y_va, p_lgb):.5f} (best_iter={lgbm.best_iteration_})  ({time.time()-t3:.1f}s)", flush=True)

        p_blend = W_SGD * p_sgd + W_MNB * p_mnb + W_LGB * p_lgb
        auc_blend = roc_auc_score(y_va, p_blend)
        fold_aucs.append(auc_blend)
        oof[va_idx] = p_blend
        print(f"  BLEND AUC={auc_blend:.5f}  fold time={time.time()-t0:.1f}s", flush=True)

    print("\n=== CV summary ===", flush=True)
    for i, a in enumerate(fold_aucs, 1):
        print(f"  fold {i}: AUC={a:.5f}", flush=True)
    print(f"  mean AUC = {np.mean(fold_aucs):.5f}  +/- {np.std(fold_aucs):.5f}", flush=True)
    print(f"  OOF   AUC = {roc_auc_score(y, oof):.5f}", flush=True)

    pd.DataFrame({"oof_pred": oof, "label": y}).to_csv(OUTPUTS / "oof_predictions.csv", index=False)

    print("\nFitting final models on FULL data for inference...", flush=True)
    t_final = time.time()
    word_vec, char_vec = build_vectorizers()
    Xw = word_vec.fit_transform(X_text)
    Xc = char_vec.fit_transform(X_text)
    X_full = hstack([Xw, Xc]).tocsr()
    print(f"  vectorized full: {X_full.shape[1]} features  ({time.time()-t_final:.1f}s)", flush=True)

    sgd_final = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=15, random_state=SEED, n_jobs=-1).fit(X_full, y)
    print("  SGD final fit done", flush=True)
    mnb_final = MultinomialNB(alpha=0.02).fit(X_full, y)
    print("  MNB final fit done", flush=True)
    # For final fit, use the median best_iteration from CV folds (no val set on full data).
    # Simpler: just use 500 rounds without early stopping.
    lgb_final = fit_lgb(X_full, y)
    print("  LGB final fit done", flush=True)

    joblib.dump(
        {
            "word_vec": word_vec,
            "char_vec": char_vec,
            "sgd": sgd_final,
            "mnb": mnb_final,
            "lgb": lgb_final,
            "weights": {"sgd": W_SGD, "mnb": W_MNB, "lgb": W_LGB},
            "cv_mean_auc": float(np.mean(fold_aucs)),
        },
        MODELS / "ensemble.joblib",
        compress=3,
    )
    print(f"\nSaved {MODELS / 'ensemble.joblib'}", flush=True)
    print(f"Total time: {time.time() - t_final:.1f}s for final fit", flush=True)


if __name__ == "__main__":
    main()
