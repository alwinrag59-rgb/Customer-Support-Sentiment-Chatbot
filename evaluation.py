from datasets import load_dataset
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

import matplotlib.pyplot as plt

from sentiment_model import analyze_sentiment

# =====================================================
# Load Dataset
# =====================================================

print("Loading TweetEval dataset...")

dataset = load_dataset(
    "cardiffnlp/tweet_eval",
    "sentiment"
)

# -----------------------------------------------------
# FAST MODE
# Evaluate only first 1000 samples
# -----------------------------------------------------

test_data = dataset["test"].select(range(1000))

# -----------------------------------------------------
# For Final Evaluation
# Uncomment the line below and comment the above line
# -----------------------------------------------------
# test_data = dataset["test"]

print(f"\nTotal Test Samples: {len(test_data)}")

# =====================================================
# Label Mapping
# =====================================================

label_map = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}

labels = ["Negative", "Neutral", "Positive"]

true_labels = []
predicted_labels = []

print("\nStarting evaluation...\n")

# =====================================================
# Prediction Loop
# =====================================================

for sample in tqdm(test_data, desc="Evaluating"):

    text = sample["text"]

    true_label = sample["label"]

    prediction = analyze_sentiment(text)

    predicted_label = label_map[
        prediction["label"].lower()
    ]

    true_labels.append(true_label)
    predicted_labels.append(predicted_label)

# =====================================================
# Metrics
# =====================================================

accuracy = accuracy_score(
    true_labels,
    predicted_labels
)

precision = precision_score(
    true_labels,
    predicted_labels,
    average="weighted"
)

recall = recall_score(
    true_labels,
    predicted_labels,
    average="weighted"
)

f1 = f1_score(
    true_labels,
    predicted_labels,
    average="weighted"
)

print("\n" + "=" * 60)

print("MODEL EVALUATION RESULTS")

print("=" * 60)

print(f"Accuracy : {accuracy:.4f}")

print(f"Precision: {precision:.4f}")

print(f"Recall   : {recall:.4f}")

print(f"F1 Score : {f1:.4f}")

print("=" * 60)

print("\nClassification Report\n")

print(
    classification_report(
        true_labels,
        predicted_labels,
        target_names=labels
    )
)

# =====================================================
# Confusion Matrix
# =====================================================

cm = confusion_matrix(
    true_labels,
    predicted_labels
)

plt.figure(figsize=(7, 6))

plt.imshow(cm)

plt.title("Confusion Matrix")

plt.colorbar()

plt.xticks(range(3), labels)

plt.yticks(range(3), labels)

plt.xlabel("Predicted Label")

plt.ylabel("True Label")

for i in range(3):
    for j in range(3):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            fontsize=12
        )

plt.tight_layout()

plt.show()

print("\nEvaluation Completed Successfully!")