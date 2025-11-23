"""
Evaluate Seq2Seq and Transformer performance using BLEU, METEOR, and ChrF.
Run: python -m src.evaluate_metrics
Generates JSON, CSV, and chart outputs under /models.
Includes error handling for legacy Keras Seq2Seq loading issues.
"""

import json
import time
import torch
import pandas as pd
import evaluate
import matplotlib.pyplot as plt
from nltk import word_tokenize
from nltk.translate.meteor_score import single_meteor_score
from tqdm import tqdm
from src.infer_transformer import load_model_from_path, translate

# Load metrics
bleu = evaluate.load("sacrebleu")
chrf = evaluate.load("chrf")

# METEOR helper
def compute_meteor(preds, refs):
    """Compute average METEOR manually using NLTK (requires tokenization)."""
    scores = []
    for pred, ref in zip(preds, refs):
        try:
            ref_tokens = word_tokenize(ref[0])
            pred_tokens = word_tokenize(pred)
            score = single_meteor_score(" ".join(ref_tokens), " ".join(pred_tokens))
        except Exception:
            score = 0.0
        scores.append(score)
    return sum(scores) / len(scores) if scores else 0.0

# Data loading
print("📘 Loading dataset sample for evaluation...")
df = pd.read_csv("data/english_arabic_250k_final.csv", dtype=str, low_memory=False).sample(500, random_state=42)
english_texts = df["english"].tolist()
references = [[ref] for ref in df["arabic"].tolist()]

results = {}
start_time = time.time()

# Transformer Evaluation
print("\n🔹 Evaluating Transformer...")
tokenizer, model, device = load_model_from_path()

preds_transformer = [translate(text, tokenizer, model, device)[0] for text in tqdm(english_texts, desc="Transformer Inference")]

bleu_t = bleu.compute(predictions=preds_transformer, references=references)
meteor_t = compute_meteor(preds_transformer, references)
chrf_t = chrf.compute(predictions=preds_transformer, references=references)

results["transformer_bleu"] = round(bleu_t["score"], 2)
results["transformer_meteor"] = round(meteor_t, 3)
results["transformer_chrf"] = round(chrf_t["score"], 2)

# Seq2Seq Evaluation (Safe Mode)
print("\n🔹 Evaluating Seq2Seq...")
try:
    from src.infer_seq2seq import load_assets, translate_en_to_ar
    eng_tok, arb_tok, eng_seq, arb_seq, seq2seq_model = load_assets()

    preds_seq2seq = [
        translate_en_to_ar(seq2seq_model, eng_tok, arb_tok, t, eng_seq.shape[1])
        for t in tqdm(english_texts, desc="Seq2Seq Inference")
    ]

    bleu_s = bleu.compute(predictions=preds_seq2seq, references=references)
    meteor_s = compute_meteor(preds_seq2seq, references)
    chrf_s = chrf.compute(predictions=preds_seq2seq, references=references)

    results["seq2seq_bleu"] = round(bleu_s["score"], 2)
    results["seq2seq_meteor"] = round(meteor_s, 3)
    results["seq2seq_chrf"] = round(chrf_s["score"], 2)

except Exception as e:
    print(f"⚠️ Seq2Seq evaluation skipped due to error: {e}")
    results["seq2seq_bleu"] = 0.0
    results["seq2seq_meteor"] = 0.0
    results["seq2seq_chrf"] = 0.0
    results["seq2seq_error"] = str(e)

# Runtime and Device Info
results["runtime_sec"] = round(time.time() - start_time, 2)
results["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

# Save results
print("\n💾 Saving evaluation results...")
with open("models/metrics_report.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)
pd.DataFrame([results]).to_csv("models/metrics_report.csv", index=False, encoding="utf-8")

# Visualization
models = ["Seq2Seq", "Transformer"]
bleu_scores = [results["seq2seq_bleu"], results["transformer_bleu"]]
meteor_scores = [results["seq2seq_meteor"], results["transformer_meteor"]]
chrf_scores = [results["seq2seq_chrf"], results["transformer_chrf"]]

plt.figure(figsize=(7, 5))
x = range(len(models))
plt.bar(x, bleu_scores, width=0.25, label="BLEU", align="center")
plt.bar([i + 0.25 for i in x], meteor_scores, width=0.25, label="METEOR", align="center")
plt.bar([i + 0.5 for i in x], chrf_scores, width=0.25, label="ChrF", align="center")
plt.xticks([i + 0.25 for i in x], models)
plt.ylabel("Score")
plt.title("Model Evaluation: BLEU, METEOR & ChrF")
plt.legend()
plt.tight_layout()
plt.savefig("models/evaluation_chart.png")
plt.close()

# Summary
print("\n✅ Evaluation complete → models/metrics_report.json, .csv, and evaluation_chart.png")
print(json.dumps(results, indent=4, ensure_ascii=False))
