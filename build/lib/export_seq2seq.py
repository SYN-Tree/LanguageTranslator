import tensorflow as tf

model = tf.keras.models.load_model("models/seq2seq_translator.keras")
model.export("models/seq2seq_translator_savedmodel")
print("✅ Exported SavedModel")
