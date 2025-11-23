"""
Merge parallel and synthetic datasets into a unified 250k dataset.
Run: python -m src.merge_datasets
"""

import pandas as pd
import os

DATA_DIR = "data"
files = [
    os.path.join(DATA_DIR, "english_arabic_50000.csv"),
    os.path.join(DATA_DIR, "backtranslated_pairs_100k.csv"),
    os.path.join(DATA_DIR, "augmented_pairs_100k.csv"),
]

existing_files = [f for f in files if os.path.exists(f)]
if not existing_files:
    print("⚠️ No dataset files found. Please run preprocessing and back-translation first.")
    exit(1)

df_all = pd.concat([pd.read_csv(f) for f in existing_files], ignore_index=True)
df_all.drop_duplicates(inplace=True)
output_path = os.path.join(DATA_DIR, "english_arabic_250k_final.csv")
df_all.to_csv(output_path, index=False)

print(f"✅ Final merged dataset saved → {output_path}")
print(f"Total sentence pairs: {len(df_all):,}")
