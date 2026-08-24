from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, classification_report

def build_input(claim: str, evidence: list[str]) -> str:
    evidence_str = " ".join(evidence)

    result = claim + ' [SEP] ' + evidence_str
    return result

def train_baseline(X_train: list[str], y_train: list[int], model_type: str = "lr"):
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)

    if model_type == 'lr':
        model = LogisticRegression(max_iter=1000)
    elif model_type == 'svm':
        model = SVC(probability=True, kernel='rbf')
    else:
        raise ValueError("the model type isn't supported.")

    model_pipeline = Pipeline([
        ('tfidf', tfidf),
        ('clf', model)
    ])

    model_pipeline.fit(X_train, y_train)

    return model_pipeline

def evaluate_baseline(pipe, X_test: list[str], y_test: list[int]) -> dict:
    predictions = pipe.predict(X_test)
    probabilities = pipe.predict_proba(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
    y_test, predictions, average='weighted')
    cm = confusion_matrix(y_test, predictions)
    cf = classification_report(y_test, predictions)

    print(cf)

    result = {
        "predictions": predictions,
        "probabilities": probabilities,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm
    }
    return result