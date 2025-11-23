import pandas as pd
import random
import os

DATA_DIR = "data"
INPUT_FILE = os.path.join(DATA_DIR, "backtranslated_pairs_100k.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "augmented_pairs_100k.csv")

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(f"Missing file: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

def add_noise(text):
    words = text.split()
    if len(words) > 3 and random.random() < 0.3:
        random.shuffle(words)
    return " ".join(words)

# Simple noise-based augmentation
df_aug = df.copy()
df_aug["english"] = df_aug["english"].apply(add_noise)

# Merge both original and augmented
df_combined = pd.concat([df, df_aug], ignore_index=True)
df_combined.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print(f"✅ Augmentation complete → {OUTPUT_FILE}")
print(f"Total pairs: {len(df_combined):,}")
