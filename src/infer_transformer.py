"""
GPU-aware inference helper for MarianMT translation.
Includes GPU status check for PyTorch + TensorFlow.
Run: python -m src.infer_transformer
"""

import torch
import tensorflow as tf
from transformers import MarianMTModel, MarianTokenizer
from src.config import TRANSFORMER_SAVE_PATH, TRANSFORMER_MODEL_NAME


def gpu_status():
    """Display TensorFlow and PyTorch GPU info"""
    print("\n🧠 GPU Environment Check")
    print("-" * 40)
    try:
        gpus_tf = tf.config.list_physical_devices('GPU')
        print(f"TensorFlow version: {tf.__version__}")
        print(f"TensorFlow GPU devices: {gpus_tf if gpus_tf else '❌ None detected'}")
    except Exception as e:
        print("⚠️ TensorFlow not available:", e)

    try:
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"Current device: {torch.cuda.get_device_name(0)}")
            print(f"CUDA device count: {torch.cuda.device_count()}")
    except Exception as e:
        print("⚠️ PyTorch not available:", e)
    print("-" * 40 + "\n")


def load_model_from_path():
    """Load MarianMT model (Helsinki-NLP/opus-mt-en-ar) with safe fallback."""
    print("🔹 Loading MarianMT Transformer...")
    try:
        tokenizer = MarianTokenizer.from_pretrained(TRANSFORMER_SAVE_PATH)
        model = MarianMTModel.from_pretrained(TRANSFORMER_SAVE_PATH)
        print("✅ Loaded from local directory.")
    except Exception:
        tokenizer = MarianTokenizer.from_pretrained(TRANSFORMER_MODEL_NAME)
        model = MarianMTModel.from_pretrained(TRANSFORMER_MODEL_NAME)
        print("✅ Downloaded from Hugging Face Hub.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"🚀 Model ready on device: {device}")
    return tokenizer, model, device


def translate(texts, tokenizer, model, device):
    if isinstance(texts, str):
        texts = [texts]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model.generate(**inputs, num_beams=4, max_length=128)
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


if __name__ == "__main__":
    gpu_status()

    tokenizer, model, device = load_model_from_path()
    print("🌍 Ready for translation! Type text or 'exit' to quit.\n")

    while True:
        s = input("Enter English or Arabic > ").strip()
        if s.lower() in {"exit", "quit"}:
            print("👋 Goodbye.")
            break
        result = translate(s, tokenizer, model, device)
        print("🈶 Translation:", result[0])
