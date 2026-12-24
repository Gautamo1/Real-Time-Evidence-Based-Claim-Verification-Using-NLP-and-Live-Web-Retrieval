# 🔍 Real-Time Evidence-Based Claim Verification Using NLP
**Portfolio:** [gautamo1.github.io](https://gautamo1.github.io) — case studies, architecture diagrams and verification notes.

A system that takes a claim, searches the web for supporting evidence, and predicts whether the claim is **SUPPORTED**, **REFUTED**, or **NOT ENOUGH INFO** using NLP and a fine-tuned DistilBERT model.

> **Verification status (Phase 2-3)**
> - The retrieval, ranking, pipeline, evaluation and model-loading logic is covered by **58 unit tests** that mock network and ML calls (`pytest`, no GPU/ML stack required).
> - The fine-tuned checkpoint is **not committed** (`models/distilbert` is gitignored) and the FEVER dataset is not bundled; the reported 94.0% metrics below have **not been reproduced**.
> - `src/evaluate.py` computes accuracy, macro/weighted F1, per-class metrics and a confusion matrix on FEVER-format JSONL when a trained checkpoint and data are supplied. It was smoke-tested on a small synthetic set against a local trained checkpoint; no benchmark score is claimed. `verify_claim()` refuses to run without a trained checkpoint instead of silently using a random classification head.

---

## 📌 Project Overview

Misinformation spreads incredibly fast, and manually checking every claim isn't practical. This project explores how NLP and live web retrieval can be combined to automate part of the fact-checking process.

The system takes a claim from the user and goes through several steps:

1. Takes a natural-language claim as input (normalized, non-empty, ≤ 1000 characters).
2. Searches the live web using Google Search through the Serper API and Wikipedia. Both sources are optional and degrade to empty results on failure.
3. Collects potentially relevant evidence from the retrieved sources.
4. Uses Sentence-BERT (`all-MiniLM-L6-v2`) cosine similarity to rank the evidence and keep the top 5.
5. Passes the claim and the most relevant evidence to a DistilBERT model fine-tuned on the FEVER dataset.
6. Returns a verdict, confidence score, supporting evidence, and source links, plus the model actually used.

---

## 🏗️ How the System Works

```text
User Claim
    │
    ▼
┌────────────────┐    ┌──────────────────┐
│   Web Search   │    │    Wikipedia     │
│   Serper API   │    │    REST API      │
└────────────────┘    └──────────────────┘
    │                       │
    └──────────┬────────────┘
               ▼
┌──────────────────────────────┐
│      Semantic Filtering      │
│  Sentence-BERT + cosine top-5│
└──────────────────────────────┘
               │
               ▼
┌──────────────────────────────┐
│       NLI Classification      │
│ DistilBERT (requires trained  │
│ checkpoint; no silent fallback)│
└──────────────────────────────┘
               │
               ▼
┌──────────────────────────────┐
│            Output             │
│ Verdict + Confidence + Links  │
└──────────────────────────────┘
```

---

## 📊 Results (reported, not reproduced here)

The metrics below are taken from the committed notebook outputs and the author's notes. The trained weights (`models/distilbert`) and FEVER data are not in the repository, so these numbers **could not be re-run or verified** during Phase 2 remediation.

| Model | Accuracy | F1 SUPPORTS | F1 REFUTES | F1 NEI | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 75.1% | 0.667 | 0.628 | 0.959 | 0.751 |
| TF-IDF + SVM (RBF) | 74.9% | 0.707 | 0.503 | 0.982 | 0.731 |
| **DistilBERT + evidence (fine-tuned)** | **94.0%** | **0.910** | **0.910** | **0.990** | **0.940** |

- `notebooks/03_training_with_evidence.ipynb` saved outputs show accuracy 0.94 / macro avg 0.94 on 9,999 examples.
- `notebooks/02_training.ipynb` saved outputs show claim-only DistilBERT accuracy around 0.62–0.63.
- `notebooks/05_baseline_comparison.ipynb` saved outputs show the TF-IDF baselines around 0.75–0.76.

### What the author learned

**REFUTES was the hardest class for the traditional models.** The reported SVM F1 on REFUTES was about 0.50 versus 0.63 for Logistic Regression.

**Evidence made a large difference.** Training DistilBERT with actual FEVER evidence sentences instead of claim text alone raised reported accuracy from ~63% to ~94%.

**Claim phrasing matters.** Small wording changes, including wrapping a claim in quotes, can change predictions.

**Recent claims are harder.** The model was trained on FEVER, built from a 2017 Wikipedia dump, so it is better suited to established facts than breaking news.

---

## 🗂️ Project Structure

```text
.
├── src/
│   ├── config.py            # env loading, labels, model paths, top-k
│   ├── retriever.py         # Serper web search + Wikipedia retrieval (bounded cache, retries)
│   ├── semantic_filter.py   # Sentence-BERT + numpy cosine ranking (top-k)
│   ├── baseline_model.py    # TF-IDF + LogisticRegression / RBF SVM training + evaluation
│   ├── nli_model.py         # DistilBERT loading/inference; refuses untrained fallback by default
│   ├── pipeline.py          # validate_claim + verify_claim (retrieve → filter → predict)
│   └── evaluate.py          # FEVER-format JSONL evaluation (requires trained checkpoint)
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_training.ipynb
│   ├── 03_training_with_evidence.ipynb
│   ├── 04_build_wiki_index.ipynb
│   └── 05_baseline_comparison.ipynb
│
├── tests/                   # unit tests (network & ML mocked)
├── app.py                   # Streamlit demo
├── requirements.txt         # full environment freeze (UTF-8; originally UTF-16LE)
├── requirements-dev.txt     # lightweight test-only dependencies
├── pytest.ini
├── .env.example
└── .github/workflows/ci.yml
```


---

## ⚙️ Setup

### 1. Clone the repository

```bash
git clone https://github.com/Gautamo1/Real-Time-Evidence-Based-Claim-Verification-Using-NLP-and-Live-Web-Retrieval.git
cd Real-Time-Evidence-Based-Claim-Verification-Using-NLP-and-Live-Web-Retrieval
```

### 2. Create a virtual environment

```bash
python -m venv venv
# Windows: venv\Scripts\activate
source venv/bin/activate
```

### 3. Install dependencies

`requirements.txt` is a full freeze of the original training/demo environment (torch, transformers, sentence-transformers, streamlit, etc.). It requires **Python 3.12+** (`numpy==2.5.2` and `scipy==1.18.1` declare `Requires-Python >=3.12`). It was **not** installed or re-validated during Phase 2 (the ML stack is multi-GB and requires a GPU/appropriate environment).

```bash
pip install -r requirements.txt
```

For the tests only, a lightweight dependency set is enough (verified locally on Python 3.11):

```bash
pip install -r requirements-dev.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root (gitignored):

```text
SERPER_API_KEY=your_key_here
```

Get a key from [serper.dev](https://serper.dev). Without a key, web search is skipped and only Wikipedia evidence is used. Never commit real keys; `.env.example` contains no secrets.

`ALLOW_UNTRAINED_FALLBACK=1` is an explicit opt-in for plumbing tests only: it loads the base `distilbert-base-uncased` with a freshly initialized classification head, and `model_used` is then reported as `untrained-fallback:...`. **Its verdicts are meaningless.**

### 5. Download the FEVER dataset (training only)

Place these under `data/raw/`: `train.jsonl`, `paper_dev.jsonl`, `paper_test.jsonl`, `wiki-pages.zip`, extracted to `data/raw/wiki-pages/`. Data is gitignored.

### 6. (Optional) Build the Wikipedia index

```bash
jupyter notebook notebooks/04_build_wiki_index.ipynb
```

### 7. Train the model

```bash
jupyter notebook notebooks/03_training_with_evidence.ipynb
```

This fine-tunes DistilBERT with 50k claim-evidence examples and must produce `models/distilbert/` (including `config.json`, tokenizer files and weight files). Checkpoint detection requires actual weights with `pre_classifier` + 3-class `classifier` parameters, so a bare base DistilBERT checkout is rejected. Without that checkpoint, inference raises `MissingTrainedModelError` with instructions.

---

## 🚀 Running the Demo

```bash
streamlit run app.py
```

The UI is served at `http://localhost:8501`. Enter a claim and press **Verify**; the sidebar example buttons populate the input. If the checkpoint is missing, the app shows the error message instead of a fake verdict. The sidebar's performance table is labelled as coming from the training notebook.

> The Streamlit UI could not be launched in the remediation environment (no Streamlit/ML stack installed); `app.py` passes syntax compilation and the pipeline behavior it calls is unit-tested.

---

## 🧪 Using the Pipeline from Python

```python
from src.pipeline import verify_claim

result = verify_claim("The Eiffel Tower is located in Paris.")

print(result["verdict"])       # SUPPORTS / REFUTES / NOT ENOUGH INFO
print(result["confidence"])    # model confidence
print(result["evidence"])      # top evidence sentences
print(result["sources"])       # titles, URLs, source types
print(result["model_used"])    # e.g. "fine-tuned:models/distilbert"
```

Notes:

- `verify_claim` checks for the trained checkpoint **before** making network calls and raises `src.nli_model.MissingTrainedModelError` if it is absent and `ALLOW_UNTRAINED_FALLBACK` is not enabled.
- The previous unused `use_baseline` argument was removed; it only relabelled `model_used` without running a baseline model. Baseline classifiers are trained/evaluated via `src/baseline_model.py` in the notebooks.
- Empty/whitespace/non-string claims and claims over 1000 characters raise `ValueError`.

---

### Evaluate on FEVER-format data

`src/evaluate.py` scores the fine-tuned checkpoint on JSONL records with `claim`, `label`
(`SUPPORTS` / `REFUTES` / `NOT ENOUGH INFO`), and FEVER `evidence` annotations (resolved through
`--wiki-index`, a pickle mapping title -> `{sentence_id: sentence}` as built by the wiki-index
notebook) or a direct `evidence_text` field.

```bash
python -m src.evaluate --data data/raw/paper_dev.jsonl \
    --wiki-index data/cache/wiki_index.pkl --limit 2000 --output evaluation_report.json
```

The report contains accuracy, macro/weighted F1, per-class precision/recall/F1/support, the
confusion matrix, and counts of evidence-backed vs claim-only examples. It refuses to score an
untrained fallback model. Place the FEVER files under `data/raw/` first (step 5) and provide a
trained checkpoint at `models/distilbert/` (or pass `--model-path`). No evaluation metrics are
shipped with this repository because the FEVER dataset is not included.

---

## ✅ Testing

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Verified in the Phase 2 remediation environment and Phase 3 review (Python 3.11, Windows): **58 passed** in ~1 s.

| Test file | Coverage |
|---|---|
| `tests/test_retriever.py` | Serper success/no-key/missing-organic/retry/backoff/invalid-JSON handling; Wikipedia parsing, sentence filtering, caching, bounded cache eviction, error degradation; evidence merge |
| `tests/test_semantic_filter.py` | cosine ranking order, single-candidate regression (old `squeeze()` bug), empty/zero vectors, model invocation with mocked encoder |
| `tests/test_nli_model.py` | trained-checkpoint detection, refusal without checkpoint, explicit/env fallback labelling, actual `model_used` strings |
| `tests/test_pipeline.py` | claim validation/normalization, fail-fast before retrieval when checkpoint missing, result shape, empty-evidence path, removed `use_baseline` switch |
| `tests/test_evaluate.py` | metric math (accuracy, macro/weighted F1, per-class P/R/F1, confusion matrix), evidence context building from FEVER annotations, training-format text construction, label filtering, refusal of missing checkpoints (predictor mocked) |

**Not covered by the automated test suite:** torch/transformers model loading and inference, SentenceTransformer encoding, `baseline_model.py` training/evaluation, live Serper/Wikipedia calls, the Streamlit UI, and notebook execution. Network and ML calls are mocked in tests. `src/evaluate.py` was additionally smoke-checked against a local trained checkpoint on a small synthetic set; no FEVER benchmark accuracy/F1 is claimed because the FEVER data is not included in the repository.

CI (`.github/workflows/ci.yml`) installs `requirements-dev.txt` on Python 3.11 and runs pytest.

---

## 🔐 Security & Privacy Notes

- **Claim text leaves your machine** when verification runs: it is sent to the Serper API when `SERPER_API_KEY` is set, and used in Wikipedia search queries. Do not submit confidential claims to the demo.
- API keys live only in `.env` (gitignored); `SERPER_API_KEY` is never logged. No credentials were present in the repository at audit time.
- Input is validated/normalized; HTTP retries are bounded; caches are bounded to prevent unbounded memory growth.
- There is no authentication/rate limiting on the Streamlit demo or library — deploy behind appropriate controls.

---

## 📚 Dataset

### FEVER — Fact Extraction and VERification

This project uses the FEVER dataset to train and evaluate the NLI model.

- **145,449** training claims, **9,999** development claims, **9,999** test claims
- Labels: `SUPPORTS`, `REFUTES`, `NOT ENOUGH INFO`
- Evidence based on the June 2017 Wikipedia dump

```bibtex
@inproceedings{Thorne18Fever,
    author = {Thorne, James and Vlachos, Andreas and Christodoulopoulos, Christos and Mittal, Arpit},
    title  = {{FEVER}: a Large-scale Dataset for Fact Extraction and {VERification}},
    booktitle = {NAACL-HLT},
    year   = {2018}
}
```

---

## 🛠️ Tech Stack

| Component | Technology |
| --- | --- |
| NLI Model | `distilbert-base-uncased` fine-tuned on FEVER |
| Semantic Filtering | `all-MiniLM-L6-v2` (Sentence-Transformers) |
| Classical Baselines | TF-IDF + Logistic Regression / RBF SVM |
| Web Search | Serper API |
| Wikipedia | Wikipedia REST API + `wikipedia` search |
| Deep Learning | PyTorch + Hugging Face Transformers (lazy imports) |
| Demo | Streamlit |
| Data Processing | Pandas, NumPy, scikit-learn |

---

## ⚠️ Limitations

- The reported 94% accuracy comes from FEVER-style evaluation and **was not reproduced**; the checkpoint and data are not in the repo, and a high FEVER score does not guarantee real-world fact-checking accuracy.
- Training data is from a 2017 Wikipedia snapshot; recent events and breaking news are harder.
- Retrieval quality bounds answer quality; Serper/Wikipedia outages reduce evidence.
- Claim phrasing, ambiguity and quoted statements can change predictions.
- English-only. No multilingual support.
- There is no license file in the repository yet (owner decision).

---

## 🔮 Future Improvements

- Publish the trained checkpoint and a reproducible evaluation script/report (with dataset hashes and exact commands).
- Add an integration test that runs retrieval + a small/fixture model end-to-end in CI with a cached checkpoint.
- Fine-tune on newer fact-checking datasets such as LIAR and FEVEROUS.
- Add multilingual support using models such as multilingual BERT.
- Replace/complement keyword web retrieval with dense retrieval (DPR + FAISS).
- Add explainability showing which evidence influenced the prediction.
- Evaluate the retrieval + classification pipeline separately from the NLI model.

---

## 👤 Author

**Gautam Kumar**
B.Tech — Data Science

[GitHub](https://github.com/Gautamo1)
