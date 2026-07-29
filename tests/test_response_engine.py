import pytest
from response_engine import generate_response

@pytest.mark.parametrize("sentiment, answer, expected_snippets", [
    ("positive", "Here is your order.", ["😊", "Here is your order.", "positive experience"]),
    ("negative", "Here is your order.", ["😔", "Here is your order.", "sorry you're facing this issue"]),
    ("neutral", "Here is your order.", ["🙂", "Here is your order.", "other questions"]),
    ("unknown", "Here is your order.", ["Here is your order."]),
    ("positive", None, ["😊", "couldn't find an answer"]),
    ("negative", None, ["😔", "couldn't find an answer", "sorry"]),
])
def test_response_generation(sentiment, answer, expected_snippets):
    """Verify correct responses are generated for various combinations."""
    resp = generate_response(sentiment, answer)
    for snippet in expected_snippets:
        assert snippet in resp
