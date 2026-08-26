import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from functools import lru_cache
from src.config import BASE_MODEL, ID2LABEL, LABEL2ID, MAX_SEQ_LENGTH, TRAINED_MODEL_PATH

MODEL_PATH = TRAINED_MODEL_PATH if os.path.exists(TRAINED_MODEL_PATH) else BASE_MODEL

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
@lru_cache(maxsize=1)
def get_tokenizer() -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    return tokenizer

@lru_cache(maxsize=1)
def get_model() -> AutoModelForSequenceClassification:
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID)
    model.to(device)
    return model

def tokenize_pair(claim: str, evidence: list[str]) -> dict:
    evidence_text = ' '.join(e[:150] for e in evidence[:2])
    tokenizer = get_tokenizer()
    encodings = tokenizer(claim, evidence_text, truncation=True, padding='max_length', max_length=MAX_SEQ_LENGTH, return_tensors='pt')
    return encodings

def predict(claim: str, evidence: list[dict]) -> tuple:
    # Extract text only for model input
    evidence_texts = [e['text'] for e in evidence]
    encodings      = tokenize_pair(claim, evidence_texts)
    model          = get_model()
    model.eval()

    with torch.no_grad():
        inputs     = {k: v.to(device) for k, v in encodings.items()}
        outputs    = model(**inputs)
        probs      = torch.softmax(outputs.logits, dim=-1)
        confidence, prediction = torch.max(probs, dim=-1)

    return ID2LABEL[int(prediction.item())], float(confidence.item())