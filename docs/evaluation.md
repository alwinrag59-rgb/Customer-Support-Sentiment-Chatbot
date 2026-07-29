# Model Evaluation

The accuracy and reliability of the Sentiment Analysis model are evaluated against the benchmark **TweetEval** dataset.

---

## Dataset Details

- **Dataset**: `cardiffnlp/tweet_eval` (Sentiment split)
- **Task**: 3-class Sentiment Classification (Negative, Neutral, Positive)
- **Split Evaluated**: Test split (Default: First 1000 items)

---

## Evaluation Implementation

The `evaluation.py` script:
1. Downloads the TweetEval benchmark.
2. Iterates over the test split, feeding instances into our RoBERTa classifier.
3. Maps outputs to integer indexes (`negative: 0, neutral: 1, positive: 2`).
4. Computes accuracy, precision, recall, and weighted F1 score using `scikit-learn`.
5. Draws and saves a matplotlib-based Confusion Matrix indicating prediction patterns.

---

## How to Run

Execute the benchmarking script:

```bash
python evaluation.py
```
After completion, a window will pop up showing the confusion matrix. Summary statistics will be logged to your console.
