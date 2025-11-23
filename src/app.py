import gradio as gr
import torch
import tensorflow as tf
import json
import re
import time
import csv
import os
from transformers import MarianMTModel, MarianTokenizer
from src.config import SEQ2SEQ_MODEL_PATH, GRADIO_SHARE
from src.infer_seq2seq import load_assets, translate_en_to_ar

# Load Transformer Models
def load_transformers():
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🧠 Loading MarianMT models on {DEVICE}...")
    models = {}
    try:
        models["en-ar"] = {
            "tokenizer": MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ar"),
            "model": MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-ar").to(DEVICE),
        }
        print("✅ EN→AR loaded")
    except Exception as e:
        print("⚠️ EN→AR failed:", e)

    try:
        models["ar-en"] = {
            "tokenizer": MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-ar-en"),
            "model": MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-ar-en").to(DEVICE),
        }
        print("✅ AR→EN loaded")
    except Exception as e:
        print("⚠️ AR→EN failed:", e)
    return models, DEVICE

# Load Both Models (Transformer + optional Seq2Seq)
def load_models():
    models = {"transformers": None, "seq2seq": None}
    try:
        transformers, device = load_transformers()
        models["transformers"] = (transformers, device)
    except Exception as e:
        print("⚠️ Transformer load failed:", e)

    try:
        eng_tok, arb_tok, eng_seq, arb_seq = load_assets()
        seq2seq_model = tf.keras.models.load_model(SEQ2SEQ_MODEL_PATH)
        models["seq2seq"] = (eng_tok, arb_tok, eng_seq, arb_seq, seq2seq_model)
        print("✅ Seq2Seq loaded.")
    except Exception as e:
        print("⚠️ Seq2Seq model not available:", e)
    return models


models = load_models()

# Utility Functions
def is_repetitive(text, threshold=0.6):
    words = re.findall(r"\w+", text)
    if len(words) < 4:
        return False
    most_common = max(set(words), key=words.count)
    return words.count(most_common) / len(words) >= threshold


def load_project_metrics():
    try:
        with open("models/metrics_report.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "BLEU": data.get("transformer_bleu", "N/A"),
            "METEOR": data.get("transformer_meteor", "N/A"),
            "ChrF": data.get("transformer_chrf", "N/A"),
            "Device": data.get("device", "Unknown"),
        }
    except FileNotFoundError:
        return {"BLEU": "N/A", "METEOR": "N/A", "ChrF": "N/A", "Device": "N/A"}

# Translation Logic
def translate_with_metrics(text, direction, backend):
    text = text.strip()
    if not text:
        return "⚠️ Please enter text to translate.", ""

    output = ""
    used_fallback = False
    start = time.time()

    # --- Transformer ---
    if backend == "Transformer (recommended)":
        transformers, device = models["transformers"]
        if transformers is None:
            return "❌ Transformer model unavailable.", ""
        tok, mdl = (
            (transformers["en-ar"]["tokenizer"], transformers["en-ar"]["model"])
            if direction == "English → Arabic"
            else (transformers["ar-en"]["tokenizer"], transformers["ar-en"]["model"])
        )
        batch = tok(text, return_tensors="pt", truncation=True, padding=True).to(device)
        translated = mdl.generate(**batch, max_length=128)
        output = tok.decode(translated[0], skip_special_tokens=True)

    # --- Seq2Seq (Fallback) ---
    elif backend == "Seq2Seq (local LSTM)":
        if models["seq2seq"] is None:
            return "⚠️ Seq2Seq model not available.", ""
        eng_tok, arb_tok, eng_seq, arb_seq, seq2seq_model = models["seq2seq"]
        output = translate_en_to_ar(seq2seq_model, eng_tok, arb_tok, text, eng_seq.shape[1])
        if is_repetitive(output) or len(output.split()) < 3:
            used_fallback = True
            transformers, device = models["transformers"]
            tok, mdl = transformers["en-ar"]["tokenizer"], transformers["en-ar"]["model"]
            batch = tok(text, return_tensors="pt", truncation=True, padding=True).to(device)
            translated = mdl.generate(**batch, max_length=128)
            output = tok.decode(translated[0], skip_special_tokens=True)

    runtime = round(time.time() - start, 2)
    metrics = load_project_metrics()
    metrics_display = (
        f"<div style='padding:10px;border-radius:8px;border:1px solid #333;"
        f"background:#111;color:#ccc;font-size:14px;'>"
        f"<b>📊 Transformer Metrics</b><br>"
        f"BLEU: <b>{metrics['BLEU']}</b> | METEOR: <b>{metrics['METEOR']}</b> | ChrF: <b>{metrics['ChrF']}</b><br>"
        f"Device: {metrics['Device']} | Runtime: {runtime}s<br>"
        f"{'💡 Auto-switched to Transformer for better accuracy.' if used_fallback else ''}"
        f"</div>"
    )
    return output, metrics_display

# Manual Flag Save
def flag_translation(input_text, output_text):
    os.makedirs("flagged", exist_ok=True)
    with open("flagged/flagged_data.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([input_text, output_text])
    return "<b>✅ Translation flagged!</b> Saved to <code>/flagged/flagged_data.csv</code>"


# Gradio Modern UI
with gr.Blocks(theme=gr.themes.Monochrome(), css="""
    .gr-button {font-size:14px !important; padding:4px 10px !important;}
    .gr-textbox textarea {font-size:15px !important; line-height:1.5 !important;}
""") as demo:
    gr.HTML("""
        <div style='text-align:center;padding:15px;border-bottom:1px solid #333;'>
            <h2 style='margin-bottom:6px;color:#f0f0f0;'>🌍 English ↔ Arabic Translator</h2>
            <p style='color:#aaa;margin:0;'>Hybrid Transformer + Seq2Seq Neural Translation System</p>
        </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                gr.Markdown("### 📝 Input")
                input_box = gr.Textbox(lines=3, label="Input Text", placeholder="Enter English or Arabic text...")
                direction = gr.Radio(["English → Arabic", "Arabic → English"],
                                     value="English → Arabic", label="Direction")
                backend = gr.Dropdown(
                    ["Transformer (recommended)", "Seq2Seq (local LSTM)"],
                    value="Transformer (recommended)",
                    label="Backend Model",
                )
                with gr.Row():
                    translate_btn = gr.Button("🚀 Translate", variant="primary", elem_id="translate-btn")
                    clear_btn = gr.Button("🧹 Clear", variant="secondary")

        with gr.Column(scale=1):
            with gr.Group():
                gr.Markdown("### 💬 Output")
                output_box = gr.Textbox(lines=3, label="Translation Output")
                with gr.Row():
                    flag_btn = gr.Button("🏳️ Flag Translation", variant="stop")
                metrics_box = gr.HTML("<p style='color:#999;'>📊 Metrics will appear here after translation.</p>")

    translate_btn.click(translate_with_metrics, inputs=[input_box, direction, backend], outputs=[output_box, metrics_box])
    clear_btn.click(lambda: ("", "", ""), outputs=[input_box, output_box, metrics_box])
    flag_btn.click(flag_translation, inputs=[input_box, output_box], outputs=metrics_box)

# Launch App
if __name__ == "__main__":
    demo.launch(share=GRADIO_SHARE)
