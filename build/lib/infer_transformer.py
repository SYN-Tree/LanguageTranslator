from transformers import MarianMTModel, MarianTokenizer
import torch
from src.config import TRANSFORMER_SAVE_PATH, TRANSFORMER_MODEL_NAME

def load_model_from_path():
    try:
        tok = MarianTokenizer.from_pretrained(TRANSFORMER_SAVE_PATH)
        model = MarianMTModel.from_pretrained(TRANSFORMER_SAVE_PATH)
    except Exception:
        tok = MarianTokenizer.from_pretrained(TRANSFORMER_MODEL_NAME)
        model = MarianMTModel.from_pretrained(TRANSFORMER_MODEL_NAME)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return tok, model, device

def translate(texts, tokenizer, model, device):
    if isinstance(texts, str):
        texts = [texts]
    inputs = tokenizer(texts, return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"].to(device)
    attn = inputs["attention_mask"].to(device)
    out = model.generate(input_ids=input_ids, attention_mask=attn, num_beams=4, max_length=128)
    return tokenizer.batch_decode(out, skip_special_tokens=True)
