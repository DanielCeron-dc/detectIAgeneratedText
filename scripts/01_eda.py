"""
CRISP-DM Phase 2: Data Understanding.
Quick EDA over the DAIGT v2 augmented training set.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "train_v2_drcat_02.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)

print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}\n")

print("Dtypes:")
print(df.dtypes, "\n")

print("Missing values per column:")
print(df.isna().sum(), "\n")

print("Class balance (label):")
print(df["label"].value_counts(dropna=False))
print(df["label"].value_counts(normalize=True).round(4), "\n")

if "source" in df.columns:
    print("Top sources:")
    print(df["source"].value_counts().head(15), "\n")

if "model" in df.columns:
    print("Top generative models:")
    print(df["model"].value_counts().head(15), "\n")

if "prompt_name" in df.columns:
    print("Prompt distribution:")
    print(df["prompt_name"].value_counts().head(15), "\n")

df["text_len_chars"] = df["text"].str.len()
df["text_len_words"] = df["text"].str.split().map(len)

print("Text length (chars) by label:")
print(df.groupby("label")["text_len_chars"].describe().round(1), "\n")

print("Text length (words) by label:")
print(df.groupby("label")["text_len_words"].describe().round(1), "\n")

print("Duplicates (exact text):", df["text"].duplicated().sum())

print("\n--- Sample human (label=0) ---")
print(df[df["label"] == 0]["text"].iloc[0][:500], "...\n")

print("--- Sample AI (label=1) ---")
print(df[df["label"] == 1]["text"].iloc[0][:500], "...\n")

summary = {
    "n_rows": len(df),
    "n_human": int((df["label"] == 0).sum()),
    "n_ai": int((df["label"] == 1).sum()),
    "mean_chars_human": float(df.loc[df.label == 0, "text_len_chars"].mean()),
    "mean_chars_ai": float(df.loc[df.label == 1, "text_len_chars"].mean()),
    "n_duplicate_texts": int(df["text"].duplicated().sum()),
}
pd.Series(summary).to_csv(OUT / "eda_summary.csv")
print(f"\nSummary written to {OUT / 'eda_summary.csv'}")
