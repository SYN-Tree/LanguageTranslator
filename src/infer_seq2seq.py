"""
Seq2Seq Inference Utilities
Handles loading tokenizers, model, and performing English → Arabic translation.
Includes Keras legacy compatibility patch for deserialization.
"""

# Compatibility patch for legacy Keras tokenizers (2.12 → 2.15 fix)
import sys
import types

# Create a dummy module placeholder for old Keras versions
if "keras.src.legacy" not in sys.modules:
    sys.modules["keras.src.legacy"] = types.ModuleType("keras.src.legacy")

# Imports
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from src.config import SEQ2SEQ_MODEL_PATH, MAX_DECODING_STEPS

# Model and tokenizer paths
TOK_SAVE = "models/tokenizers.pkl"
SEQ_SAVE = "models/sequences.npz"

# Load tokenizers and sequence data
def load_assets():
    """Load saved tokenizers and training sequences."""
    with open(TOK_SAVE, "rb") as f:
        toks = pickle.load(f)
    data = np.load(SEQ_SAVE, allow_pickle=True)
    return toks["eng"], toks["arb"], data["eng_seq"], data["arb_seq"]

# Translate English → Arabic (Seq2Seq inference)
def translate_en_to_ar(model, eng_tok, arb_tok, text, maxlen):
    """Perform greedy decoding using the trained Seq2Seq model."""
    seq = eng_tok.texts_to_sequences([text])
    seq = pad_sequences(seq, maxlen=maxlen, padding='post')

    target = np.zeros((1, 1), dtype=int)
    decoded = []
    seen_tokens = set()

    for _ in range(MAX_DECODING_STEPS):
        out = model.predict([seq, target], verbose=0)
        token = np.argmax(out[0, -1, :])

        if token == 0 or token in seen_tokens:
            break  # stop if PAD or repeating token
        seen_tokens.add(token)

        word = arb_tok.index_word.get(token, '')
        if word in ('<end>', ''):
            break
        decoded.append(word)
        target = np.array([[token]])

    return " ".join(decoded)
