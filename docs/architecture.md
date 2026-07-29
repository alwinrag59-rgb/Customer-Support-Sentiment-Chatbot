# Architecture Description

A deep dive into the design and component workflow of the Sentiment Aware Customer Support Chatbot.

---

## Data Pipeline Flow

```
1. Input Text (User)
       │
       ▼
2. preprocessing.py (Regex cleanup: lowercase, URLs, @mentions, hashtag removal, punctuation, extra spaces)
       │
       ▼
3. sentiment_model.py (Twitter RoBERTa Base Model returns Label & Confidence Score)
       │
       ├─────────────────────────────────┐
       ▼                                 ▼
4. faq_engine.py                  5. response_engine.py
   (Calculates Cosine Similarity     (Adapts FAQ response tone based
   between input TF-IDF vector       on the detected sentiment)
   and data/faq.csv questions. 
   Uses 0.35 similarity cutoff)
       │                                 │
       └────────────────┬────────────────┘
                        ▼
                 6. app.py
                 (Streamlit Main Controller renders
                 UI, updates sidebar statistics,
                 Plotly graphs, and writes logs)
```

---

## Key Modules

### Preprocessing (`preprocessing.py`)
Standardizes text to prevent parsing errors and ensures clean TF-IDF matching. Removes noise such as punctuation, links, duplicate whitespaces, and raw symbols while keeping alphanumeric tokens.

### Sentiment Model (`sentiment_model.py`)
Leverages Hugging Face's pipeline loader to fetch `cardiffnlp/twitter-roberta-base-sentiment-latest`. It outputs probability-based classification mapping: positive, neutral, or negative sentiment.

### FAQ Engine (`faq_engine.py`)
Computes vectors using Scikit-learn's `TfidfVectorizer` (with English stop words enabled). Then uses `cosine_similarity` to identify matching pre-coded FAQ answers from the dataset. Returns a matching string or fallback error if similarities score lower than `0.35`.

### Response Engine (`response_engine.py`)
Accepts the detected sentiment and retrieved answer, combining them using pre-built sentiment-aware customer support templates.

### Main App (`app.py`)
The hub containing Streamlit controllers. Handles tabs, sidebar layouts, Plotly visualization charts, logging triggers, session variables, and custom CSS theme adjustments.
