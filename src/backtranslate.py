"""
Back-translate 100k English sentences → Arabic using pretrained MarianMT.
Run: python -m src.backtranslate
"""

import pandas as pd
from transformers import MarianTokenizer, MarianMTModel
import torch
import os

DATA_DIR = "data"
ENGLISH_FILE = os.path.join(DATA_DIR, "english_mono_100k.txt")
OUTPUT_FILE = os.path.join(DATA_DIR, "backtranslated_pairs_100k.csv")

print("🌍 Loading MarianMT model for English→Arabic back-translation...")

model_name = "Helsinki-NLP/opus-mt-en-ar"
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

print(f"✅ Model loaded on {device.upper()}")

# Read monolingual English file
if not os.path.exists(ENGLISH_FILE):
    raise FileNotFoundError(f"Missing {ENGLISH_FILE}")

with open(ENGLISH_FILE, "r", encoding="utf-8") as f:
    sentences = [line.strip() for line in f.readlines() if line.strip()]

batch_size = 8
translated_pairs = []

print("🧠 Back-translating English → Arabic...")
for i in range(0, len(sentences), batch_size):
    batch = sentences[i:i+batch_size]
    inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(device)
    translated = model.generate(**inputs, max_length=256)
    outputs = [tokenizer.decode(t, skip_special_tokens=True) for t in translated]
    translated_pairs.extend(zip(batch, outputs))
    print(f"  → Processed {i+len(batch):,}/{len(sentences):,}")

# Save as CSV
df = pd.DataFrame(translated_pairs, columns=["english", "arabic"])
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print(f"✅ Back-translation complete → {OUTPUT_FILE}")
print(f"Total pairs: {len(df):,}")
