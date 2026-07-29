import pytest
from preprocessing import preprocess_text
from response_engine import generate_response

@pytest.mark.parametrize("scenario, raw_text, expected_clean", [
    ("emoji only", "😀😂", ""),
    ("url only", "http://example.com https://test.org", ""),
    ("special characters", "!@#$%^&*()", ""),
    ("empty string", "", ""),
    ("whitespace", "     ", ""),
    ("mixed languages", "Hello Bonjour Hola", "hello bonjour hola")
])
def test_preprocessing_regressions(scenario, raw_text, expected_clean):
    """Ensure previously fixed bugs with edge cases do not return."""
    assert preprocess_text(raw_text) == expected_clean

def test_invalid_sentiment_regression():
    """Ensure response engine doesn't crash on invalid sentiment labels."""
    resp = generate_response("random_invalid_label", "The answer.")
    assert resp == "The answer."
    
def test_none_answer_regression():
    """Ensure response engine handles None answers properly across all sentiments."""
    for sentiment in ["positive", "neutral", "negative", "unknown"]:
        resp = generate_response(sentiment, None)
        assert "I couldn't find an answer" in resp
