# Claim Verifier — Evidence-Based Claim Verification with NLP and Live Web Retrieval

**Portfolio:** [gautamo1.github.io](https://gautamo1.github.io) · **Interactive demo:** `streamlit run app.py` (see [Running the demo](#running-the-demo))

A system that takes a natural-language claim, gathers candidate evidence from live web search and Wikipedia, ranks that evidence by semantic relevance, and classifies the claim as **SUPPORTS**, **REFUTES** or **NOT ENOUGH INFO** using a fine-tuned DistilBERT NLI model. It returns a verdict, confidence score, the evidence sentences and titles/URLs, and the model actually used.

**The problem it addresses.** Manual fact-checking is search, reading and judgement repeated for every claim. This project turns that into a reproducible pipeline: retrieve evidence, filter it for relevance, then judge support. The engineering interest is in the separation between retrieval, semantic filtering and NLI classification, and in being honest about what the model can and cannot do — in particular, refusing to produce a confident verdict when the trained checkpoint is missing rather than falling back to a randomly initialised classification head.

**What is in this repository**

- `src/` — the pipeline modules: retrieval, semantic filter, NLI model wrapper, TF-IDF baselines, CLI evaluation, config.
- `app.py` — a Streamlit demo with example claims and a sidebar summary of reported metrics.
- `notebooks/` — the original EDA, training, wiki-index and baseline-comparison notebooks.
- `tests/` — pytest suite covering retrieval, ranking, pipeline, evaluation metrics and checkpoint handling with network and ML calls mocked.

> **About the reported metrics.** The accuracy figures below come from saved outputs in the training notebooks. The trained checkpoint (`models/distilbert`) and the FEVER dataset are not committed, so those numbers **are not reproduced by this repository** and are presented as historical notebook results, not as a verified benchmark of the current code.

## How it works

```mermaid
flowchart LR
  C["Claim"] --> V["validate_claim<br/>non-empty, ≤ 1000 chars, normalised"]
  V --> CK{"trained checkpoint<br/>present?"}
  CK -->|"no"| ERR["MissingTrainedModelError<br/>before any network call"]
  CK -->|"yes"| R["Retriever<br/>Serper web search + Wikipedia"]
  R --> F["Semantic filter<br/>all-MiniLM-L6-v2 cosine top-5"]
  F --> N["NLI model<br/>DistilBERT · SUPPORTS / REFUTES / NEI"]
  N --> O["Verdict + confidence + evidence + sources + model_used"]
```

1. **Validate and normalise.** `src/pipeline.py::validate_claim` requires a non-empty string, normalises whitespace and rejects claims longer than 1,000 characters. Non-string input raises `ValueError`.
2. **Check the checkpoint first.** `verify_claim` verifies that a trained checkpoint exists before any retrieval, and raises `src.nli_model.MissingTrainedModelError` with instructions if it does not. A checkpoint is considered trained only when its weight files contain `pre_classifier` and a 3-class `classifier`; a bare `distilbert-base-uncased` download is rejected.
3. **Retrieve.** `src/retriever.py` queries Serper (Google results through the Serper API) when `SERPER_API_KEY` is set, and the `wikipedia` package for Wikipedia results. Serper calls retry up to 3 times with exponential backoff; failures in either source degrade to empty results so the other can still contribute. Retrieved evidence is cached in a bounded FIFO cache (128 entries).
4. **Filter.** `src/semantic_filter.py` encodes the claim and each evidence candidate with Sentence-BERT (`all-MiniLM-L6-v2`), computes cosine similarity with NumPy and keeps the top 5 evidence candidates.
5. **Classify.** `src/nli_model.py` runs DistilBERT over claim–evidence pairs and returns a label (`SUPPORTS`, `REFUTES`, `NOT ENOUGH INFO`) with a confidence score. The result includes `verdict`, `confidence`, `evidence`, `sources` and `model_used` (for example `fine-tuned:models/distilbert`).

Sources are optional: without `SERPER_API_KEY`, web search is skipped and Wikipedia evidence is used on its own. Failures are bounded (retry count, cache size, top-k) so a flaky search API does not hang the pipeline.

### Reported results (from notebook outputs, not reproduced here)

The following table reflects the metrics recorded in the committed notebooks and earlier notes. The trained weights and FEVER data are not in the repository, so these numbers could not be re-run from the code here.

| Model | Accuracy | F1 SUPPORTS | F1 REFUTES | F1 NEI | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 75.1% | 0.667 | 0.628 | 0.959 | 0.751 |
| TF-IDF + SVM (RBF) | 74.9% | 0.707 | 0.503 | 0.982 | 0.731 |
| DistilBERT + evidence (fine-tuned) | 94.0% | 0.910 | 0.910 | 0.990 | 0.940 |

- `notebooks/03_training_with_evidence.ipynb` saved outputs show accuracy 0.94 and macro average 0.94 on 9,999 examples.
- `notebooks/02_training.ipynb` saved outputs show claim-only DistilBERT accuracy around 0.62–0.63.
- `notebooks/05_baseline_comparison.ipynb` saved outputs show the TF-IDF baselines around 0.75–0.76.

**Observations from those experiments (author's notes):** REFUTES was the hardest class for the traditional models; training DistilBERT on claim–evidence pairs rather than claim text alone made the largest difference in the reported numbers; small wording changes, including wrapping a claim in quotes, can change predictions; and the model was trained on FEVER, built from a 2017 Wikipedia dump, so recent claims are harder.

### Evaluation script

`src/evaluate.py` scores a trained checkpoint on FEVER-format JSONL records with `claim`, `label` (`SUPPORTS` / `REFUTES` / `NOT ENOUGH INFO`) and FEVER `evidence` annotations. Evidence is resolved through `--wiki-index` (a pickle mapping `title -> {sentence_id: sentence}` as built by the wiki-index notebook) or taken from a direct `evidence_text` field. The report contains accuracy, macro and weighted F1, per-class precision/recall/F1/support, the confusion matrix, and counts of evidence-backed versus claim-only examples. It refuses to score an untrained fallback model.

```bash
python -m src.evaluate --data data/raw/paper_dev.jsonl \
    --wiki-index data/cache/wiki_index.pkl --limit 2000 --output evaluation_report.json
```

No benchmark metrics are shipped with this repository because the FEVER dataset and checkpoint are not included.

## Stack

| Component | Technology |
| --- | --- |
| NLI model | `distilbert-base-uncased` fine-tuned on FEVER (3 labels) |
| Semantic filtering | `all-MiniLM-L6-v2` (Sentence-Transformers) with NumPy cosine similarity |
| Classical baselines | TF-IDF + Logistic Regression / RBF SVM (`src/baseline_model.py`, notebooks) |
| Web search | Serper API |
| Wikipedia | `wikipedia` package search and page summaries |
| Deep learning | PyTorch + Hugging Face Transformers (lazy imports) |
| Demo | Streamlit |
| Data processing | pandas, NumPy, scikit-learn |
| Tests / CI | pytest with mocked network and ML calls; GitHub Actions on Python 3.11 (lightweight requirements) |

## Project structure

```text
.
├── src/
│   ├── config.py            # env loading, labels, model paths, top-k
│   ├── retriever.py         # Serper + Wikipedia retrieval, retries, bounded cache
│   ├── semantic_filter.py   # Sentence-BERT + NumPy cosine ranking (top-k)
│   ├── baseline_model.py    # TF-IDF + LogisticRegression / RBF SVM training + evaluation
│   ├── nli_model.py         # DistilBERT loading/inference; refuses untrained fallback by default
│   ├── pipeline.py          # validate_claim + verify_claim (retrieve -> filter -> predict)
│   └── evaluate.py          # FEVER-format JSONL evaluation CLI (requires trained checkpoint)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_training.ipynb
│   ├── 03_training_with_evidence.ipynb
│   ├── 04_build_wiki_index.ipynb
│   └── 05_baseline_comparison.ipynb
├── tests/                   # unit tests (network and ML mocked)
├── app.py                   # Streamlit demo
├── requirements.txt         # full environment freeze (training + demo)
├── requirements-dev.txt     # lightweight test-only dependencies
├── .env.example
└── .github/workflows/ci.yml
```

## Setup

Python 3.12+ is required for the full `requirements.txt` freeze (`numpy==2.5.2` and `scipy==1.18.1` declare `Requires-Python >=3.12`). The lightweight test set runs on Python 3.11 or newer.

```bash
git clone https://github.com/Gautamo1/Real-Time-Evidence-Based-Claim-Verification-Using-NLP-and-Live-Web-Retrieval.git
cd Real-Time-Evidence-Based-Claim-Verification-Using-NLP-and-Live-Web-Retrieval

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Full stack (multi-GB: torch, transformers, sentence-transformers, streamlit, ...)
pip install -r requirements.txt

# Or only the tests:
pip install -r requirements-dev.txt
```

The full dependency freeze was not installed in the environment where the tests were run; the tests use the lightweight requirements. Expect model downloads (DistilBERT, `all-MiniLM-L6-v2`) on first use and a GPU or enough CPU/RAM for evaluation.

### Configuration

Create a `.env` file in the project root (gitignored):

```text
SERPER_API_KEY=your_key_here
```

Get a key from [serper.dev](https://serper.dev). Without a key, web search is skipped and only Wikipedia evidence is used. `.env.example` contains no secrets.

`ALLOW_UNTRAINED_FALLBACK=1` is an explicit opt-in intended for plumbing tests only: it loads the base `distilbert-base-uncased` with a freshly initialised classification head and reports `model_used` as `untrained-fallback:...`. Its verdicts are meaningless; do not enable it for real use.

### Training data and checkpoint (only needed to train or evaluate)

Place the FEVER files under `data/raw/` (gitignored): `train.jsonl`, `paper_dev.jsonl`, `paper_test.jsonl`, and `wiki-pages.zip` extracted to `data/raw/wiki-pages/`.

```bash
# Optional: build the Wikipedia evidence index
jupyter notebook notebooks/04_build_wiki_index.ipynb

# Train: fine-tunes DistilBERT on claim-evidence examples and writes models/distilbert/
jupyter notebook notebooks/03_training_with_evidence.ipynb
```

The checkpoint directory must contain `config.json`, the tokenizer files and weight files with `pre_classifier` and a 3-class `classifier`. Without it, inference raises `MissingTrainedModelError` with setup instructions.

## Running the demo

```bash
streamlit run app.py
```

The UI is served at `http://localhost:8501`. Enter a claim and press **Verify**; sidebar example buttons populate the input. If the checkpoint is missing, the app shows the error message instead of a fake verdict. The sidebar's performance table is labelled as coming from the training notebook. The Streamlit UI was not launched in the environment where the tests were run; `app.py` passes syntax compilation and the pipeline it calls is unit-tested with mocks.

## Using the pipeline from Python

```python
from src.pipeline import verify_claim

result = verify_claim("The Eiffel Tower is located in Paris.")

print(result["verdict"])       # SUPPORTS / REFUTES / NOT ENOUGH INFO
print(result["confidence"])    # model confidence
print(result["evidence"])      # top evidence sentences
print(result["sources"])       # titles, URLs, source types
print(result["model_used"])    # e.g. "fine-tuned:models/distilbert"
```

`verify_claim` checks for the trained checkpoint before making network calls. Empty, whitespace-only, non-string or over-1,000-character claims raise `ValueError`. The baseline classifiers are trained and evaluated separately via `src/baseline_model.py` in the notebooks; the pipeline itself always uses the NLI model.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Recorded local result (Python 3.12, Windows): **58 passed**. Network and ML calls are mocked; no GPU or heavy ML stack is needed.

| Test file | Coverage |
| --- | --- |
| `tests/test_retriever.py` | Serper success / no key / missing organic / retry / backoff / invalid JSON; Wikipedia parsing, sentence filtering, caching, bounded cache eviction, error degradation; evidence merge |
| `tests/test_semantic_filter.py` | Cosine ranking order, single-candidate handling, empty/zero vectors, model invocation with a mocked encoder |
| `tests/test_nli_model.py` | Trained-checkpoint detection, refusal without checkpoint, explicit/env fallback labelling, actual `model_used` strings |
| `tests/test_pipeline.py` | Claim validation and normalisation, fail-fast before retrieval when the checkpoint is missing, result shape, empty-evidence path |
| `tests/test_evaluate.py` | Metric maths (accuracy, macro/weighted F1, per-class precision/recall/F1, confusion matrix), evidence context building from FEVER annotations, training-format text construction, label filtering, refusal of missing checkpoints |

CI (`.github/workflows/ci.yml`) installs `requirements-dev.txt` on Python 3.11 and runs pytest.

**Not covered by the automated suite:** torch/transformers model loading and inference, SentenceTransformer encoding, `baseline_model.py` training/evaluation, live Serper/Wikipedia calls, the Streamlit UI and notebook execution. Real checkpoint inference and the reported FEVER numbers were not reproduced in the test environment.

## Dataset

**FEVER — Fact Extraction and VERification** is used to train and evaluate the NLI model: 145,449 training claims, 9,999 development claims, 9,999 test claims, labels `SUPPORTS`, `REFUTES` and `NOT ENOUGH INFO`, with evidence based on the June 2017 Wikipedia dump.

```bibtex
@inproceedings{Thorne18Fever,
    author = {Thorne, James and Vlachos, Andreas and Christodoulopoulos, Christos and Mittal, Arpit},
    title  = {{FEVER}: a Large-scale Dataset for Fact Extraction and {VERification}},
    booktitle = {NAACL-HLT},
    year   = {2018}
}
```

## Security and privacy

- **Claim text leaves your machine** when verification runs: it is sent to the Serper API when `SERPER_API_KEY` is set and used in Wikipedia search queries. Do not submit confidential claims.
- API keys live only in `.env` (gitignored) and `SERPER_API_KEY` is not logged.
- Input is validated and normalised; HTTP retries and caches are bounded.
- There is no authentication or rate limiting on the Streamlit demo or the library; deploy behind appropriate controls.

## Limitations

- **The reported 94% accuracy comes from FEVER-style evaluation and is not reproduced here.** The checkpoint and dataset are not in the repository, and a high FEVER score does not guarantee real-world fact-checking accuracy.
- **The model needs a trained checkpoint.** Out of the box, `verify_claim` refuses to run; training or supplying `models/distilbert` is required.
- Training data comes from a 2017 Wikipedia snapshot; recent events and breaking news are harder.
- Retrieval quality bounds answer quality; Serper or Wikipedia outages reduce evidence (the pipeline degrades to whatever evidence remains).
- Claim phrasing, ambiguity and quoted statements can change predictions.
- English-only; no multilingual support.
- The Streamlit demo and full ML inference path were not re-verified in the test environment; the automated suite mocks them.
- `confidence` is the model's score, not a calibrated probability of correctness.

## Future improvements

- Publish a trained checkpoint and a reproducible evaluation run (dataset hashes and exact commands).
- An integration test that runs retrieval plus a small/fixture model end to end in CI with a cached checkpoint.
- Fine-tune or evaluate on newer fact-checking datasets such as LIAR and FEVEROUS.
- Multilingual support with a multilingual encoder.
- Replace or complement keyword web retrieval with dense retrieval (DPR + FAISS).
- Explainability showing which evidence tokens influenced the prediction, and calibration of confidence.
- Evaluate the retrieval + filtering stage separately from the NLI classifier.

## Author

**Gautam Kumar** — B.Tech, Data Science · [GitHub](https://github.com/Gautamo1)

## License

MIT — see [`LICENSE`](LICENSE).
