import gradio as gr, torch, tensorflow as tf
from src.config import TRANSFORMER_SAVE_PATH, SEQ2SEQ_MODEL_PATH, GRADIO_SHARE
from src.infer_transformer import load_model_from_path, translate
from src.infer_seq2seq import load_assets, translate_en_to_ar

def load_models():
    models = {}
    try:
        models["transformer"] = load_model_from_path()
    except Exception as e:
        print("Transformer not available:", e)
        models["transformer"] = None
    try:
        eng_tok, arb_tok, eng_seq, arb_seq = load_assets()
        seq_model = tf.keras.models.load_model(SEQ2SEQ_MODEL_PATH)
        models["seq2seq"] = (eng_tok, arb_tok, eng_seq, arb_seq, seq_model)
    except Exception as e:
        print("Seq2Seq not available:", e)
        models["seq2seq"] = None
    return models

models = load_models()

def translate_with_choice(text, direction, backend):
    if backend == "Transformer (recommended)":
        if not models["transformer"]:
            return "Transformer unavailable."
        tok, model, device = models["transformer"]
        return translate(text, tok, model, device)[0]
    else:
        if not models["seq2seq"]:
            return "Seq2Seq model unavailable."
        eng_tok, arb_tok, eng_seq, arb_seq, seq_model = models["seq2seq"]
        return translate_en_to_ar(seq_model, eng_tok, arb_tok, text, eng_seq.shape[1])

iface = gr.Interface(
    fn=translate_with_choice,
    inputs=[
        gr.Textbox(lines=3, label="Input Text"),
        gr.Radio(["English → Arabic", "Arabic → English"], value="English → Arabic"),
        gr.Radio(["Transformer (recommended)", "Seq2Seq (local)"], value="Transformer (recommended)")
    ],
    outputs=gr.Textbox(lines=3, label="Translation"),
    title="English ↔ Arabic Translator",
    description="Choose backend: Transformer (pretrained) or Seq2Seq (your trained model)."
)

if __name__ == "__main__":
    iface.launch(share=GRADIO_SHARE)
