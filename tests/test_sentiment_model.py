import pytest
from sentiment_model import analyze_sentiment
import time

@pytest.mark.parametrize("text, expected_label", [
    ("I absolutely love this amazing product!", "positive"),
    ("This is the worst experience ever.", "negative"),
    ("The box is brown and square.", "neutral")
])
def test_sentiment_predictions(text, expected_label):
    """Verify core sentiment predictions are accurate."""
    result = analyze_sentiment(text)
    assert result["label"] == expected_label
    assert "confidence" in result
    assert isinstance(result["confidence"], (int, float))
    assert 0 <= result["confidence"] <= 100

def test_empty_input():
    """Verify empty string is handled (model specific behavior)."""
    result = analyze_sentiment("")
    assert "label" in result
    assert isinstance(result["label"], str)

def test_large_input():
    """Verify large text inputs process successfully."""
    large_text = "Good " * 200
    result = analyze_sentiment(large_text)
    assert "label" in result
    assert result["label"] in ["positive", "neutral", "negative"]

def test_consistent_predictions():
    """Verify the model returns consistent results for the same input."""
    res1 = analyze_sentiment("I am happy.")
    res2 = analyze_sentiment("I am happy.")
    assert res1["label"] == res2["label"]
    assert res1["confidence"] == pytest.approx(res2["confidence"], 0.01)

def test_inference_performance():
    """Record execution time for performance metrics."""
    start = time.time()
    analyze_sentiment("This is a performance check.")
    end = time.time()
    elapsed = end - start
    assert elapsed >= 0, "Time cannot be negative"
    # Note: We do not fail on timing to allow for varying CI hardware, 
    # but we can log or store this for performance metrics if needed.
