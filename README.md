# 🔍 Real-Time Evidence-Based Claim Verification Using NLP

A system that takes a claim, searches the web for supporting evidence, and predicts whether the claim is **SUPPORTED**, **REFUTED**, or **NOT ENOUGH INFO** using NLP and a fine-tuned DistilBERT model.

---

## 📌 Project Overview

Misinformation spreads incredibly fast, and manually checking every claim isn't practical. This project explores how NLP and live web retrieval can be combined to automate part of the fact-checking process.

The system takes a claim from the user and goes through several steps:

1. Takes a natural-language claim as input.
2. Searches the live web using Google Search through the Serper API and Wikipedia.
3. Collects potentially relevant evidence from the retrieved sources.
4. Uses Sentence-BERT to rank the evidence based on semantic similarity to the claim.
5. Passes the claim and the most relevant evidence to a DistilBERT model fine-tuned on the FEVER dataset.
6. Returns a verdict, confidence score, supporting evidence, and source links.

The main idea is to focus on the **relationship between a claim and its evidence**, rather than simply looking at writing style or assuming that a particular website is trustworthy.

---

## 🏗️ How the System Works

```text
User Claim
    │
    ▼
┌─────────────────────────┐
│   Text Preprocessing    │
│      spaCy / NLTK       │
└─────────────────────────┘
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
│  Sentence-BERT + similarity  │
│       Top-5 evidence         │
└──────────────────────────────┘
               │
               ▼
┌──────────────────────────────┐
│       NLI Classification      │
│         DistilBERT            │
│   Claim + Evidence → Verdict  │
└──────────────────────────────┘
               │
               ▼
┌──────────────────────────────┐
│            Output             │
│ Verdict + Confidence + Links  │
└──────────────────────────────┘
```

---

## 📊 Results

### Model Comparison

| Model                        |  Accuracy | F1 SUPPORTS | F1 REFUTES |    F1 NEI |  Macro F1 |
| ---------------------------- | --------: | ----------: | ---------: | --------: | --------: |
| TF-IDF + Logistic Regression |     75.1% |       0.667 |      0.628 |     0.959 |     0.751 |
| TF-IDF + LinearSVM           |     74.9% |       0.707 |      0.503 |     0.982 |     0.731 |
| **DistilBERT (ours)**        | **94.0%** |   **0.910** |  **0.910** | **0.990** | **0.940** |

### Training Progression

| Training Setup                               | Accuracy | What I observed                                       |
| -------------------------------------------- | -------: | ----------------------------------------------------- |
| DistilBERT, claim only, 20k samples          |      57% | The model was heavily biased toward SUPPORTS          |
| DistilBERT, claim only, 50k + class weights  |      63% | Better class balance, but REFUTES was still difficult |
| DistilBERT, claim + article titles           |     ~65% | Titles alone didn't provide enough evidence           |
| **DistilBERT, claim + FEVER sentences, 50k** |  **94%** | Adding actual evidence produced a major improvement   |

### What I Learned

**REFUTES was the hardest class for the traditional models.**
The SVM achieved only 0.50 F1 on REFUTES, while Logistic Regression achieved 0.63. This suggests that identifying contradictions is harder than simply matching words between a claim and a document.

**Evidence made a huge difference.**
The biggest improvement came when I trained DistilBERT using both the claim and actual FEVER evidence sentences. Accuracy increased from 63% to 94%, which showed how important the quality of the evidence is to the task.

**The way a claim is written matters.**
I noticed that small changes in phrasing could affect predictions. For example, putting a claim inside quotation marks could sometimes confuse the model and cause it to predict NEI.

**Recent claims are more challenging.**
The model was trained using the FEVER dataset, which is based on Wikipedia data from 2017. Because of this, it is naturally better suited to established factual claims than breaking news or very recent events.

---

## 🗂️ Project Structure

```text
claim-verifier/
│
├── src/
│   ├── config.py
│   ├── retriever.py
│   ├── semantic_filter.py
│   ├── baseline_model.py
│   ├── nli_model.py
│   ├── pipeline.py
│   └── evaluate.py
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_training.ipynb
│   ├── 03_training_with_evidence.ipynb
│   ├── 04_fetch_evidence.ipynb
│   ├── 05_build_wiki_index.ipynb
│   └── 06_baseline_comparison.ipynb
│
├── data/
│   ├── raw/
│   │   ├── train.jsonl
│   │   ├── paper_dev.jsonl
│   │   ├── paper_test.jsonl
│   │   └── wiki-pages/
│   │
│   ├── processed/
│   └── cache/
│       └── wiki_index.pkl
│
├── models/
│   └── distilbert/
│
├── app.py
├── requirements.txt
└── .env
```

---

## ⚙️ Setup

### 1. Clone the repository

```bash
git clone https://github.com/Gautamo1/Real-Time-Evidence-Based-Claim-Verification-Using-NLP-and-Live-Web-Retrieval.git
cd claim-verifier
```

### 2. Create a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install torch transformers datasets sentence-transformers
pip install scikit-learn pandas numpy requests python-dotenv
pip install wikipedia-api wikipedia streamlit httpx
```

### 4. Configure the API key

Create a `.env` file in the project root:

```text
SERPER_API_KEY=your_key_here
```

You can get a Serper API key from [serper.dev](https://serper.dev).

### 5. Download the FEVER dataset

Download the FEVER dataset files and place them inside `data/raw/`.

The project uses:

* `train.jsonl`
* `paper_dev.jsonl`
* `paper_test.jsonl`
* `wiki-pages.zip`

Extract the Wikipedia dump into:

```text
data/raw/wiki-pages/
```

### 6. Build the Wikipedia index

Run:

```bash
jupyter notebook notebooks/05_build_wiki_index.ipynb
```

Running the notebook creates a sentence-level Wikipedia index from the FEVER Wikipedia dump.

### 7. Train the model

Run:

```bash
jupyter notebook notebooks/03_training_with_evidence.ipynb
```

This fine-tunes DistilBERT using 50k FEVER examples with claim-evidence pairs.

---

## 🚀 Running the Demo

The project includes a Streamlit interface.

Start it with:

```bash
streamlit run app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

You can enter a claim and see the predicted verdict along with the retrieved evidence and source links.

---

## 🧪 Using the Pipeline from Python

The complete verification pipeline can also be called directly:

```python
from src.pipeline import verify_claim

result = verify_claim(
    "The Eiffel Tower is located in Paris."
)

print(result["verdict"])
print(result["confidence"])
print(result["evidence"])
print(result["sources"])
```

A result contains:

* `verdict` — SUPPORTS, REFUTES, or NOT ENOUGH INFO
* `confidence` — model confidence
* `evidence` — retrieved evidence sentences
* `sources` — source titles, URLs, and source type

---

## 📚 Dataset

### FEVER — Fact Extraction and VERification

This project uses the FEVER dataset to train and evaluate the NLI model.

The dataset contains:

* **145,449** training claims
* **9,999** development claims
* **9,999** test claims
* Three labels:

  * SUPPORTS
  * REFUTES
  * NOT ENOUGH INFO

The evidence is based on Wikipedia articles from the June 2017 Wikipedia dump.

### Citation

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

| Component           | Technology                               |
| ------------------- | ---------------------------------------- |
| NLI Model           | `distilbert-base-uncased`                |
| Semantic Filtering  | `all-MiniLM-L6-v2`                       |
| Classical Baselines | TF-IDF + Logistic Regression / LinearSVM |
| Web Search          | Serper API                               |
| Wikipedia           | Wikipedia REST API                       |
| Deep Learning       | PyTorch + Hugging Face Transformers      |
| Demo                | Streamlit                                |
| Data Processing     | Pandas, NumPy, scikit-learn              |

---

## ⚠️ Limitations

There are several limitations to keep in mind.

**Training data is relatively old.**
The model learns from Wikipedia-based claims from around 2017, so it may not perform as well on recent events, breaking news, or rapidly changing information.

**The system depends on retrieval quality.**
Even a strong classifier cannot make a good decision if the retrieved evidence is irrelevant or incomplete. If the search API or Wikipedia is unavailable, the system has less information to work with.

**Claim phrasing can affect predictions.**
Ambiguous wording, slang, brand names, and quoted statements can sometimes make both retrieval and classification more difficult.

**The current system is English-only.**
It does not currently support multilingual claims or evidence.

**A high model score does not guarantee real-world fact-checking accuracy.**
The reported 94% accuracy comes from the evaluation setup used with FEVER-style data. Real-world claims are more diverse and can require multiple sources, temporal reasoning, and domain-specific knowledge.

---

## 🔮 Future Improvements

There are several directions I would like to explore next:

* Fine-tune the model on newer fact-checking datasets such as LIAR and FEVEROUS.
* Add multilingual support using models such as multilingual BERT.
* Replace or complement keyword-based web retrieval with dense retrieval using DPR and FAISS.
* Improve evidence ranking and source selection.
* Add explainability so users can see which parts of the evidence influenced the prediction.
* Better handle recent events and time-sensitive claims.
* Evaluate the complete retrieval + classification pipeline separately from the FEVER classification model.

---

## 👤 Author

**Gautam Kumar**
B.Tech — Data Science

[GitHub](https://github.com/Gautamo1)
