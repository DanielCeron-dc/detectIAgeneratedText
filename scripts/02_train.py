"""
CRISP-DM Phases 3-4: Data Preparation + Modeling.
CPU-only TF-IDF (word + char) -> ensemble of SGD log-loss + MultinomialNB + LightGBM.
Trains with 5-fold stratified CV on DAIGT v2, reports per-fold AUC, persists artifacts.
"""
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

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "train_v2_drcat_02.csv"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
MODELS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

SEED = 42
N_SPLITS = 5

# Ensemble blending weights — tuned heuristically; favor MNB (typically strongest on this task).
W_SGD, W_MNB, W_LGB = 0.30, 0.45, 0.25


def build_vectorizers():
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
        max_features=200_000,
        strip_accents="unicode",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
        max_features=300_000,
    )
    return word_vec, char_vec


def fit_lgb(X, y):
    model = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary",
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X, y)
    return model


def main():
    print("Loading data...")
    df = pd.read_csv(DATA)
    print(f"  rows={len(df)}  human={int((df.label==0).sum())}  ai={int((df.label==1).sum())}")

    X_text = df["text"].astype(str).values
    y = df["label"].astype(int).values

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(df))
    fold_aucs = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_text, y), start=1):
        t0 = time.time()
        print(f"\n--- Fold {fold}/{N_SPLITS} ---")
        X_tr_text, X_va_text = X_text[tr_idx], X_text[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        word_vec, char_vec = build_vectorizers()
        Xw_tr = word_vec.fit_transform(X_tr_text)
        Xw_va = word_vec.transform(X_va_text)
        Xc_tr = char_vec.fit_transform(X_tr_text)
        Xc_va = char_vec.transform(X_va_text)
        X_tr = hstack([Xw_tr, Xc_tr]).tocsr()
        X_va = hstack([Xw_va, Xc_va]).tocsr()
        print(f"  vectorized: word={Xw_tr.shape[1]} char={Xc_tr.shape[1]} total={X_tr.shape[1]}  ({time.time()-t0:.1f}s)")

        # --- SGD logistic regression (calibrated via decision_function -> sigmoid)
        t1 = time.time()
        sgd = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=20, random_state=SEED, n_jobs=-1)
        sgd.fit(X_tr, y_tr)
        p_sgd = 1 / (1 + np.exp(-sgd.decision_function(X_va)))
        print(f"  SGD AUC={roc_auc_score(y_va, p_sgd):.5f}  ({time.time()-t1:.1f}s)")

        # --- Multinomial NB
        t2 = time.time()
        mnb = MultinomialNB(alpha=0.02)
        mnb.fit(X_tr, y_tr)
        p_mnb = mnb.predict_proba(X_va)[:, 1]
        print(f"  MNB AUC={roc_auc_score(y_va, p_mnb):.5f}  ({time.time()-t2:.1f}s)")

        # --- LightGBM (uses sparse matrix natively)
        t3 = time.time()
        lgbm = fit_lgb(X_tr, y_tr)
        p_lgb = lgbm.predict_proba(X_va)[:, 1]
        print(f"  LGB AUC={roc_auc_score(y_va, p_lgb):.5f}  ({time.time()-t3:.1f}s)")

        p_blend = W_SGD * p_sgd + W_MNB * p_mnb + W_LGB * p_lgb
        auc_blend = roc_auc_score(y_va, p_blend)
        fold_aucs.append(auc_blend)
        oof[va_idx] = p_blend
        print(f"  BLEND AUC={auc_blend:.5f}  fold time={time.time()-t0:.1f}s")

    print("\n=== CV summary ===")
    for i, a in enumerate(fold_aucs, 1):
        print(f"  fold {i}: AUC={a:.5f}")
    print(f"  mean AUC = {np.mean(fold_aucs):.5f}  +/- {np.std(fold_aucs):.5f}")
    print(f"  OOF   AUC = {roc_auc_score(y, oof):.5f}")

    # Persist OOF + train final ensemble on full data for inference
    pd.DataFrame({"oof_pred": oof, "label": y}).to_csv(OUTPUTS / "oof_predictions.csv", index=False)

    print("\nFitting final models on FULL data for inference...")
    word_vec, char_vec = build_vectorizers()
    Xw = word_vec.fit_transform(X_text)
    Xc = char_vec.fit_transform(X_text)
    X_full = hstack([Xw, Xc]).tocsr()

    sgd_final = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=20, random_state=SEED, n_jobs=-1).fit(X_full, y)
    mnb_final = MultinomialNB(alpha=0.02).fit(X_full, y)
    lgb_final = fit_lgb(X_full, y)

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
    print(f"Saved {MODELS / 'ensemble.joblib'}")


if __name__ == "__main__":
    main()
