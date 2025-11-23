import os, math, pickle, numpy as np, tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from src.config import SEQ2SEQ_MODEL_PATH, BATCH_SIZE, EPOCHS
from src.model_seq2seq import build_seq2seq

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
print("🚀 Training Seq2Seq...")

TOK_SAVE = "models/tokenizers.pkl"
SEQ_SAVE = "models/sequences.npz"

def main():
    data = np.load(SEQ_SAVE, allow_pickle=True)
    eng_seq, arb_seq = data["eng_seq"], data["arb_seq"]

    with open(TOK_SAVE, "rb") as f:
        toks = pickle.load(f)
    eng_tok, arb_tok = toks["eng"], toks["arb"]

    vocab_inp = len(eng_tok.word_index) + 1
    vocab_tar = len(arb_tok.word_index) + 1
    model = build_seq2seq(vocab_inp, vocab_tar)
    model.compile(optimizer=Adam(), loss=SparseCategoricalCrossentropy())

    decoder_target = np.expand_dims(arb_seq, -1)
    def gen(x1, x2, y, bs):
        total = len(x1)
        while True:
            for i in range(0, total, bs):
                yield ((x1[i:i+bs], x2[i:i+bs]), y[i:i+bs])

    steps = math.ceil(len(eng_seq)/BATCH_SIZE)
    model.fit(gen(eng_seq, arb_seq, decoder_target, BATCH_SIZE),
              steps_per_epoch=steps, epochs=EPOCHS)
    model.save(SEQ2SEQ_MODEL_PATH)
    model.export("models/seq2seq_translator_savedmodel")
    print("✅ Model saved & exported")

if __name__ == "__main__":
    main()
