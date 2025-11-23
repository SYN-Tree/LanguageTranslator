import tensorflow as tf
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense
from tensorflow.keras.models import Model
from src.config import EMBEDDING_DIM, LSTM_UNITS

def build_seq2seq(vocab_inp, vocab_tar, embedding_dim=EMBEDDING_DIM, units=LSTM_UNITS):
    encoder_inputs = Input(shape=(None,))
    enc_emb = Embedding(vocab_inp, embedding_dim, mask_zero=True)(encoder_inputs)
    _, state_h, state_c = LSTM(units, return_state=True)(enc_emb)
    encoder_states = [state_h, state_c]

    decoder_inputs = Input(shape=(None,))
    dec_emb = Embedding(vocab_tar, embedding_dim, mask_zero=True)(decoder_inputs)
    dec_lstm = LSTM(units, return_sequences=True, return_state=True)
    dec_out, _, _ = dec_lstm(dec_emb, initial_state=encoder_states)
    dec_dense = Dense(vocab_tar, activation="softmax")(dec_out)
    return Model([encoder_inputs, decoder_inputs], dec_dense)
