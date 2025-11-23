# gpu_check.py
import torch
import tensorflow as tf

print("🧠 GPU STATUS CHECK\n" + "-" * 40)

# --- PyTorch Check ---
print(f"Torch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}\n")

# --- TensorFlow Check ---
print(f"TensorFlow version: {tf.__version__}")
gpus = tf.config.list_physical_devices('GPU')
print(f"TF GPU devices: {gpus if gpus else '❌ None detected'}")

if not gpus:
    print("\n⚠️  TensorFlow GPU not detected. If using RTX 3050, try:")
    print("   pip uninstall tensorflow-intel -y")
    print("   pip install tensorflow==2.15.0")
