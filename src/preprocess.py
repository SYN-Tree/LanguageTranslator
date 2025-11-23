import os, pickle, numpy as np, tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from src.config import LOCAL_DATA_DIR, SAMPLE_SIZE
from src.utils import load_df, ensure_dirs

DATA_CSV = f"{LOCAL_DATA_DIR}/english_arabic_{SAMPLE_SIZE}.csv"
TOK_SAVE = "models/tokenizers.pkl"
SEQ_SAVE = "models/sequences.npz"

def main():
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    ensure_dirs()
    print("Loading data...")
    df = load_df(DATA_CSV)
    english = df["english"].astype(str).tolist()
    arabic = df["arabic"].astype(str).tolist()

    eng_tok = Tokenizer(filters='', oov_token='<OOV>', num_words=20000)
    arb_tok = Tokenizer(filters='', oov_token='<OOV>', num_words=20000)
    eng_tok.fit_on_texts(english)
    arb_tok.fit_on_texts(arabic)

    eng_seq = pad_sequences(eng_tok.texts_to_sequences(english), maxlen=30, padding="post")
    arb_seq = pad_sequences(arb_tok.texts_to_sequences(arabic), maxlen=30, padding="post")

    with open(TOK_SAVE, "wb") as f:
        pickle.dump({"eng": eng_tok, "arb": arb_tok}, f)
    np.savez(SEQ_SAVE, eng_seq=eng_seq, arb_seq=arb_seq)

    print("✅ Saved tokenizers:", TOK_SAVE)
    print("✅ Saved sequences:", SEQ_SAVE)
    print("Shapes:", eng_seq.shape, arb_seq.shape)

if __name__ == "__main__":
    main()
