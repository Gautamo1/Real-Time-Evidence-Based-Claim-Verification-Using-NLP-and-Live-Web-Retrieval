import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from functools import lru_cache
from src.config import MODEL_NAME, ID2LABEL, LABEL2ID, MAX_SEQ_LENGTH

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
@lru_cache(maxsize=1)
def get_tokenizer() -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return tokenizer

@lru_cache(maxsize=1)
def get_model() -> AutoModelForSequenceClassification:
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID)
    model.to(device)
    return model

def tokenize_pair(claim: str, evidence: list[str]) -> dict:
    evidence_text = ' '.join(evidence)
    tokenizer = get_tokenizer()
    encodings = tokenizer(claim, evidence_text, truncation=True, padding='max_length', max_length=MAX_SEQ_LENGTH, return_tensors='pt')
    return encodings

def predict(claim: str, evidence: list[str]) -> tuple:
    encodings = tokenize_pair(claim, evidence)
    model = get_model()
    model.eval()

    with torch.no_grad():
        inputs = {k:v.to(device) for k, v in encodings.items()}

        outputs = model(**inputs)

        logits = outputs.logits

        probabilities = torch.softmax(logits, dim=-1)

        confidence, prediction = torch.max(probabilities, dim=-1)
        confidence = float(confidence.item())
        prediction = ID2LABEL[int(prediction.item())]

    

        return (prediction, confidence)