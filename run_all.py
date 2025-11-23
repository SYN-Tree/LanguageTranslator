"""
Universal launcher for the English ↔ Arabic Translator.
Runs the complete workflow:
dataset → preprocess → seq2seq → transformer → export → evaluate → app.
"""

import os
import sys
import subprocess
from datetime import datetime

# Environment & NLTK Tokenizer Check (ensures METEOR evaluation works)
import nltk
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    print("📦 NLTK 'punkt' not found — downloading...")
    nltk.download("punkt")

# Optional: Quick System & GPU Check
try:
    import torch, tensorflow as tf
    print("\n📊 Environment Check")
    print(f" - Torch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f" - TensorFlow: {tf.__version__} | Built with CUDA: {tf.test.is_built_with_cuda()} | GPUs: {tf.config.list_physical_devices('GPU')}")
except Exception as e:
    print(f"⚠️ Environment check skipped: {e}")

# Directory Setup
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
DATA_DIR = os.path.join(ROOT_DIR, "data")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Helper Function
def run_step(name, cmd, check=None):
    """Run each pipeline step with skip logic and error handling."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{timestamp}] 🔹 Step: {name}")

    if check and os.path.exists(check):
        print(f"✅ Skipped ({check} exists)")
        return

    try:
        subprocess.run(cmd, check=True, shell=True)
        print(f"✅ Completed: {name}")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed {name}: {e}")
        sys.exit(1)

# Pipeline Start
print("\n🚀 English ↔ Arabic Translator — Full Pipeline")

# Pipeline Steps
steps = [
    # DATA PIPELINE
    ("Download dataset",
        "python -m src.download_dataset",
        os.path.join(DATA_DIR, "english_arabic_50000.csv")),

    ("Collect monolingual English (100k)",
        "python -m src.collect_wiki",
        os.path.join(DATA_DIR, "english_mono_100k.txt")),

    ("Back-Translation (synthetic data)",
        "python -m src.backtranslate",
        os.path.join(DATA_DIR, "backtranslated_pairs_100k.csv")),

    ("Data Augmentation",
        "python -m src.augment_data",
        os.path.join(DATA_DIR, "augmented_pairs_100k.csv")),

    ("Merge Datasets",
        "python -m src.merge_datasets",
        os.path.join(DATA_DIR, "english_arabic_250k_final.csv")),

    # MODEL TRAINING
    ("Preprocess data",
        "python -m src.preprocess",
        os.path.join(MODELS_DIR, "tokenizers.pkl")),

    ("Train Seq2Seq",
        "python -m src.train_seq2seq",
        os.path.join(MODELS_DIR, "seq2seq_translator.keras")),

    ("Prepare Transformer",
        "python -m src.train_transformer",
        os.path.join(MODELS_DIR, "transformer_marienar")),

    ("Export Seq2Seq",
        "python -m src.export_seq2seq",
        os.path.join(MODELS_DIR, "seq2seq_translator_savedmodel")),

    # FINAL EVALUATION
    ("Evaluate Metrics",
        "python -m src.evaluate_metrics",
        os.path.join(MODELS_DIR, "metrics_report.json")),
]

# Execute All Steps Sequentially
for name, cmd, check in steps:
    run_step(name, cmd, check)

# Launch Gradio App
print("\n🌐 Launching Gradio App...")
try:
    subprocess.run("python -m src.app", check=True, shell=True)
    print("✅ Gradio App running successfully.")
except subprocess.CalledProcessError as e:
    print(f"⚠️ Gradio App launch failed: {e}")

print("\n🏁 Pipeline Completed Successfully!")
