import numpy as np, pickle, tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from src.config import SEQ2SEQ_MODEL_PATH, MAX_DECODING_STEPS

TOK_SAVE = "models/tokenizers.pkl"
SEQ_SAVE = "models/sequences.npz"

def load_assets():
    with open(TOK_SAVE, "rb") as f:
        toks = pickle.load(f)
    data = np.load(SEQ_SAVE, allow_pickle=True)
    return toks["eng"], toks["arb"], data["eng_seq"], data["arb_seq"]

def translate_en_to_ar(model, eng_tok, arb_tok, text, maxlen):
    seq = pad_sequences(eng_tok.texts_to_sequences([text]), maxlen=maxlen, padding="post")
    target = np.zeros((1,1))
    result = []
    for _ in range(MAX_DECODING_STEPS):
        out = model.predict([seq, target], verbose=0)
        token = np.argmax(out[0,-1,:])
        if token == 0: break
        word = arb_tok.index_word.get(token, "")
        result.append(word)
        target = np.array([[token]])
    return " ".join(result)
