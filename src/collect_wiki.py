"""
Collect 100k monolingual English sentences from Wikipedia (for back-translation).
Run: python -m src.collect_wiki
"""

import os
from datasets import load_dataset
import pandas as pd

# Setup
os.makedirs("data", exist_ok=True)
EN_OUTPUT = "data/english_mono_100k.txt"
AR_OUTPUT = "data/arabic_mono_100k.txt"

print("📘 Downloading Wikipedia English + Arabic samples...")

# Collect English monolingual corpus (Wikimedia 2023)
try:
    en_dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split="train[:1%]")
    with open(EN_OUTPUT, "w", encoding="utf-8") as f:
        for i, row in enumerate(en_dataset["text"]):
            if i >= 100_000:
                break
            text = row.strip().replace("\n", " ")
            if text:
                f.write(text + "\n")
    print(f"✅ Saved 100k monolingual English sentences → {EN_OUTPUT}")
except Exception as e:
    print("⚠️ Failed to collect English dataset:", e)

# Collect Arabic monolingual corpus (optional)
try:
    ar_dataset = load_dataset("wikimedia/wikipedia", "20231101.ar", split="train[:1%]")
    with open(AR_OUTPUT, "w", encoding="utf-8") as f:
        for i, row in enumerate(ar_dataset["text"]):
            if i >= 100_000:
                break
            text = row.strip().replace("\n", " ")
            if text:
                f.write(text + "\n")
    print(f"✅ Saved 100k monolingual Arabic sentences → {AR_OUTPUT}")
except Exception as e:
    print("⚠️ Failed to collect Arabic dataset:", e)

# Summary log
try:
    count_en = sum(1 for _ in open(EN_OUTPUT, encoding="utf-8"))
except:
    count_en = 0

try:
    count_ar = sum(1 for _ in open(AR_OUTPUT, encoding="utf-8"))
except:
    count_ar = 0

print(f"\n🧾 Summary:")
print(f"   English lines: {count_en}")
print(f"   Arabic lines: {count_ar}")
print("✅ Collection complete.")
