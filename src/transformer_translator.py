"""
Bidirectional Transformer Translator for English ↔ Arabic
Automatically switches between 'opus-mt-en-ar' and 'opus-mt-ar-en'
"""

import torch
from transformers import MarianMTModel, MarianTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model names
MODEL_EN_AR = "Helsinki-NLP/opus-mt-en-ar"
MODEL_AR_EN = "Helsinki-NLP/opus-mt-ar-en"

print(f"🧠 Loading MarianMT models on {DEVICE}...")

# Load both models once (cached in memory)
tokenizer_en_ar = MarianTokenizer.from_pretrained(MODEL_EN_AR)
model_en_ar = MarianMTModel.from_pretrained(MODEL_EN_AR).to(DEVICE)

tokenizer_ar_en = MarianTokenizer.from_pretrained(MODEL_AR_EN)
model_ar_en = MarianMTModel.from_pretrained(MODEL_AR_EN).to(DEVICE)

print("✅ Loaded both EN→AR and AR→EN models successfully.")


def translate_transformer(text, direction="en-ar", max_length=128):
    """Translate text based on direction (en-ar or ar-en)"""
    if not text.strip():
        return ""

    if direction == "en-ar":
        tokenizer, model = tokenizer_en_ar, model_en_ar
    elif direction == "ar-en":
        tokenizer, model = tokenizer_ar_en, model_ar_en
    else:
        raise ValueError("Invalid direction. Use 'en-ar' or 'ar-en'.")

    batch = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(DEVICE)
    generated = model.generate(**batch, max_length=max_length)
    result = tokenizer.decode(generated[0], skip_special_tokens=True)
    return result.strip()
