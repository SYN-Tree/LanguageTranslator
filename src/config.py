DATASET_NAME = "oddadmix/english-arabic-translations"
LOCAL_DATA_DIR = "data"
SAMPLE_SIZE = 50000
RANDOM_STATE = 42

# Seq2Seq
EMBEDDING_DIM = 128
LSTM_UNITS = 256
BATCH_SIZE = 32
EPOCHS = 30
VALIDATION_SPLIT = 0.1
MAX_DECODING_STEPS = 50

# Paths
SEQ2SEQ_MODEL_PATH = "models/seq2seq_translator.keras"
TRANSFORMER_MODEL_NAME = "Helsinki-NLP/opus-mt-en-ar"
TRANSFORMER_SAVE_PATH = "models/transformer_marienar"

# Gradio
GRADIO_SHARE = False
