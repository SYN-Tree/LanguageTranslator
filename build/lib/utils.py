import os, pandas as pd

def ensure_dirs():
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

def save_df(df, path):
    df.to_csv(path, index=False, encoding="utf-8")

def load_df(path):
    return pd.read_csv(path, encoding="utf-8")
