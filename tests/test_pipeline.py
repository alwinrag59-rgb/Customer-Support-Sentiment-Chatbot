import pytest
from preprocessing import preprocess_text
from sentiment_model import analyze_sentiment
from faq_engine import FAQEngine
from response_engine import generate_response

def test_end_to_end_pipeline():
    """Verify the entire data flow from raw user input to final generated response."""
    
    faq = FAQEngine()
    
    raw_input = "Hello! Where is my order??? 😀 #urgent"
    
    # 1. Preprocessing
    cleaned_input = preprocess_text(raw_input)
    assert cleaned_input == "hello where is my order urgent"
    
    # 2. Sentiment Analysis
    sentiment_res = analyze_sentiment(cleaned_input)
    assert sentiment_res["label"] in ["positive", "neutral", "negative"]
    assert isinstance(sentiment_res["confidence"], float)
    
    # 3. FAQ Engine
    faq_answer = faq.get_answer(cleaned_input)
    # Corrected expectation according to data/faq.csv
    assert faq_answer == "You can track your order from the Orders page using your tracking number."
    
    # 4. Response Generation
    final_response = generate_response(sentiment_res["label"], faq_answer)
    assert "You can track your order from the Orders page using your tracking number." in final_response
    assert len(final_response) > len(faq_answer)
