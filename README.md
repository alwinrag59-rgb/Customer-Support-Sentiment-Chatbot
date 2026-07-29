# Sentiment Aware Customer Support Chatbot

An AI-powered customer support chatbot that performs real-time sentiment analysis using Hugging Face RoBERTa, delivers emotion-aware responses, retrieves FAQ answers intelligently, and provides interactive analytics through a modern Streamlit interface.

---

## 📖 Project Overview

This repository contains the complete codebase for a professional-grade **Sentiment Aware Customer Support Chatbot**. The solution automatically classifies the emotional tone of customer queries (Positive, Neutral, Negative) using state-of-the-art transformer models, searches a locally indexable FAQ knowledge base using TF-IDF and Cosine Similarity, and outputs an appropriate support response tailored to the detected sentiment.

The project features:
* **Interactive Streamlit Web Dashboard**: Theme-adaptive (Light/Dark mode) UI with charts, gauges, session duration trackers, and exportable logs.
* **Hugging Face Sentiment Classification**: Uses the `cardiffnlp/twitter-roberta-base-sentiment-latest` model.
* **TF-IDF & Cosine Similarity FAQ Matching**: Fast, highly optimized matching system with an outlier threshold of 0.35.
* **Robust Test Framework**: Comprehensive suite of unit, integration, and regression tests leveraging `pytest` and reaching 90%+ code coverage.
* **Session Logging**: Extended automatic session CSV logging including response latency and token confidence.

---

## 🏗️ Architecture

```
User Input
   ↓
Text Preprocessing (preprocessing.py)
   ↓
RoBERTa Sentiment Classifier (sentiment_model.py) ──→ Detected Sentiment (Label + Confidence)
   ↓
FAQ Engine Search (faq_engine.py) ──→ Match Found? (Yes/No)
   ↓
Response Generator (response_engine.py) ──→ Customize Tone based on Sentiment
   ↓
Streamlit UI Dashboard (app.py) ──→ Live Charts & Export Formats (CSV, JSON, TXT)
```

---

## 📂 Folder Structure

```
.
├── data/
│   └── faq.csv                  # FAQ Knowledge Base (CSV format)
├── docs/
│   ├── installation.md          # Guide to setting up the environment
│   ├── user_guide.md            # Interactive user manual
│   ├── architecture.md          # Comprehensive data flow diagram
│   ├── testing.md               # Explanation of the test suite
│   ├── evaluation.md            # Benchmark details on TweetEval
│   └── deployment.md            # Guide to hosting the Streamlit app
├── images/
│   └── screenshot_placeholder.png
├── logs/                        # Session CSV logs (ignored by git)
├── tests/
│   ├── conftest.py              # Test fixtures and mocking setups
│   ├── test_app.py              # App routing & session tests
│   ├── test_chatbot.py          # Chatbot CLI interface tests
│   ├── test_download_dataset.py # HF Dataset downloader test
│   ├── test_evaluation.py       # Metrics evaluator script tests
│   ├── test_export.py           # Format export tests
│   ├── test_faq_engine.py       # TF-IDF retrieval tests
│   ├── test_logging.py          # Session logger tests
│   ├── test_pipeline.py         # End-to-end integration tests
│   ├── test_preprocessing.py    # Text regex cleaning tests
│   ├── test_regression.py       # Edge cases regression suite
│   └── test_response_engine.py  # Response decorator tests
├── .gitignore
├── app.py                       # Main Streamlit Application
├── chatbot.py                   # CLI Interactive Chatbot Interface
├── download_dataset.py          # Helper to pre-download the benchmark dataset
├── evaluation.py                # Standalone test/metrics evaluation script
├── faq_engine.py                # TF-IDF Retrieval logic
├── LICENSE                      # MIT License
├── preprocessing.py             # Regex cleaning and text standardization
├── pyproject.toml               # Poetry/Build system configuration (optional)
├── pytest.ini                   # Pytest options & Coverage thresholds
├── requirements.txt             # Project dependencies
├── response_engine.py           # Emotion-aware templates generator
└── sentiment_model.py           # Hugging Face Pipeline Loader
```

---

## 🛠️ Technology Stack

* **Core Language**: Python 3.9+
* **Frontend UI**: Streamlit
* **Deep Learning Framework**: PyTorch
* **NLP Models**: Hugging Face Transformers (`cardiffnlp/twitter-roberta-base-sentiment-latest`)
* **Vector Retrieval**: Scikit-learn (TF-IDF Vectorizer + Cosine Similarity)
* **Data Handling**: Pandas & NumPy
* **Visualization**: Plotly Express & Plotly Graph Objects
* **Test Architecture**: Pytest, Pytest-Cov, Pytest-HTML

---

## 🚀 Installation & Running

For complete setup guides, refer to [docs/installation.md](docs/installation.md) and [docs/user_guide.md](docs/user_guide.md).

### 1. Clone the Repository
```bash
git clone https://github.com/alwinrag59-rgb/customer-support-sentiment-chatbot.git
cd customer-support-sentiment-chatbot
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Dashboard
```bash
streamlit run app.py
```

### 4. Run the CLI Chatbot (Alternative)
```bash
python chatbot.py
```

---

## 🧪 Testing

We employ `pytest` for validation and quality control. The test suite automatically measures performance latency, validates edge cases, and enforces a **90% coverage threshold** via `pytest.ini`.

Run all tests:
```bash
python -m pytest
```

Run tests with verbose logs:
```bash
python -m pytest -v
```

Generate test & coverage reports:
The test execution generates an HTML test report `test_report.html` and a coverage folder `coverage_report/`.

---

## 📊 Model Evaluation

The model classification performance is verified on the standard **TweetEval** dataset. 

To run the standalone evaluation:
```bash
python evaluation.py
```

### Typical Results:
* **Accuracy**: ~72% (depending on the sample split size)
* **Precision**: ~74%
* **Recall**: ~72%
* **F1 Score**: ~72%

---

## 📜 License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.

---

## 👤 Author

* **Alwin Rag**
* GitHub Profile: [https://github.com/alwinrag59-rgb](https://github.com/alwinrag59-rgb)
