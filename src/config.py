import os
from dotenv import load_dotenv

load_dotenv()

SERPER_API_KEY = os.getenv('SERPER_API_KEY')
TOP_K_EVIDENCE = 5
MAX_SEQ_LENGTH = 512
BATCH_SIZE=16
EPOCHS=3
BASE_MODEL="distilbert-base-uncased"
TRAINED_MODEL_PATH='models/distilbert'
LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
LABEL2ID = {
    "SUPPORTS":0,
    "REFUTES":1,
    "NOT ENOUGH INFO":2
}
ID2LABEL = {
    0:"SUPPORTS",
    1:"REFUTES",
    2:"NOT ENOUGH INFO"
}