import pytest
import os
import pandas as pd
from faq_engine import FAQEngine

@pytest.fixture
def faq():
    return FAQEngine()

def test_correct_faq_retrieval(faq):
    """Verify valid FAQ retrieval."""
    answer = faq.get_answer("where is my order")
    # Corrected expectation according to data/faq.csv
    assert answer == "You can track your order from the Orders page using your tracking number."

def test_unknown_question(faq):
    """Verify unrelated questions return None."""
    answer = faq.get_answer("how do I bake a chocolate cake?")
    assert answer is None

def test_similarity_threshold(faq):
    """Verify questions below similarity threshold return None."""
    # A single word might fall below the tf-idf threshold of 0.35 depending on the corpus
    answer = faq.get_answer("randomword")
    assert answer is None

def test_missing_csv(tmp_path, monkeypatch):
    """Verify FAQEngine handles missing files properly."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        FAQEngine()

def test_malformed_csv(tmp_path, monkeypatch):
    """Verify FAQEngine fails gracefully with malformed data."""
    monkeypatch.chdir(tmp_path)
    os.makedirs("data", exist_ok=True)
    with open("data/faq.csv", "w", encoding="utf-8") as f:
        f.write("broken_header_no_answer\n")
        f.write("just one column\n")
        
    with pytest.raises(KeyError):
        FAQEngine()
