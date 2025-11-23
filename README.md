***English ↔ Arabic Translator — Environment Setup***

This updated guide ensures:
## Transformer (Helsinki-NLP/opus-mt-en-ar) loads correctly
## GPU acceleration for PyTorch (RTX 3050)
## TensorFlow working (GPU or CPU depending on Python version)

Full GPU Environment 
## Works with both TensorFlow (GPU) + PyTorch (GPU)
## Python 3.11.x required

## 1. Install Python 3.11.9 (64-bit)
-> https://www.python.org/downloads/release/python-3119/
✔ Check “Add Python to PATH”
Uncheck “Disable path length limit”
Restart PyCharm or your terminal

Verify:
***
python -c "import platform; print(platform.architecture(), platform.python_version())"
***
# Expected: ('64bit', '3.11.x')

## 2. Create fresh environment
***
cd C:\Users\Bucky\PycharmProjects\LanguageTranslator
Remove-Item -Recurse -Force .venv311 -ErrorAction SilentlyContinue
python -m venv .venv311
.venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
***

## 3. Install Core Dependencies (with CUDA 12.1 Support)
***
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
***

## 3.1 Update Gradio (UI compatibility fix)
Gradio 4.44.1 adds stable support for CSV flagging (replaces deprecated flagging_dir).
***
pip install -U gradio==4.44.1
***

## 3.2 Install Evaluation Dependencies
These are required for BLEU, METEOR, and visualization metrics.
***
pip install evaluate sacrebleu nltk matplotlib
python -m nltk.downloader punkt
***

## 4. Verify GPU availability
***
python -c "import torch; print('Torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0))"
python -c "import tensorflow as tf; print('TF', tf.__version__, '| Built with CUDA:', tf.test.is_built_with_cuda(), '| GPUs:', tf.config.list_physical_devices('GPU'))"
***

## 5. Run the translator app
***
python run_all.py
***

## 6. Individual metric re-evaluation (if needed)
***
python -m src.evaluate_metrics
***

System is running in a “hybrid GPU mode”:
PyTorch → Compiled with CUDA 12.1 → uses your RTX 3050 (nvidia-smi).
TensorFlow 2.15.0 → CPU build only → lacks CUDA-enabled wheel on Windows at the moment.

So technically:
1. “Full GPU” for the Transformer (inference and translation)
2. “CPU fallback” for the Seq2Seq model (training phase)


COMPLETE RUNNABLE CODE
`python -c "import platform; print(platform.architecture(), platform.python_version())"
cd C:\Users\Bucky\PycharmProjects\LanguageTranslator
Remove-Item -Recurse -Force .venv311 -ErrorAction SilentlyContinue
python -m venv .venv311
.venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
pip install -U gradio==4.44.1
pip install evaluate sacrebleu nltk matplotlib
python -m nltk.downloader punkt
python -c "import torch; print('Torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0))"
python -c "import tensorflow as tf; print('TF', tf.__version__, '| Built with CUDA:', tf.test.is_built_with_cuda(), '| GPUs:', tf.config.list_physical_devices('GPU'))"
python run_all.py
`