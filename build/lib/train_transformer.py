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

def translate(texts, tok, model, device):
    if isinstance(texts, str): texts = [texts]
    enc = tok(texts, return_tensors="pt", padding=True)
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    out = model.generate(input_ids=ids, attention_mask=mask, num_beams=4, max_length=128)
    return tok.batch_decode(out, skip_special_tokens=True)
