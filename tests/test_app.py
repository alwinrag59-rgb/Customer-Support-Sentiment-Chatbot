import pytest
from app import (
    init_session_state, clear_chat, process_user_input, 
    get_sentiment_badge_class, render_about_page, render_welcome_screen,
    main
)
from unittest.mock import patch, MagicMock
import uuid
import time
import streamlit as st

def test_session_state_initialization(mock_session_state):
    init_session_state()
    assert "session_id" in mock_session_state
    assert isinstance(mock_session_state["session_id"], str)
    assert mock_session_state["messages"] == []
    assert mock_session_state["stats"]["positive"] == 0
    assert mock_session_state["stats"]["neutral"] == 0
    assert mock_session_state["stats"]["negative"] == 0
    assert isinstance(mock_session_state["stats"]["confidences"], list)
    assert isinstance(mock_session_state["stats"]["inference_times"], list)

def test_clear_chat(mock_session_state):
    mock_session_state["session_id"] = "old-session"
    mock_session_state["messages"] = [{"role": "user", "content": "hi"}]
    mock_session_state["stats"] = {
        "positive": 5, "neutral": 2, "negative": 1,
        "confidences": [99, 85], "inference_times": [0.1, 0.2]
    }
    
    clear_chat()
    
    assert mock_session_state["session_id"] != "old-session"
    assert len(mock_session_state["messages"]) == 0
    assert mock_session_state["stats"]["positive"] == 0
    assert mock_session_state["stats"]["neutral"] == 0
    assert mock_session_state["stats"]["negative"] == 0
    assert len(mock_session_state["stats"]["confidences"]) == 0
    assert len(mock_session_state["stats"]["inference_times"]) == 0

def test_get_sentiment_badge_class():
    assert get_sentiment_badge_class("positive") == "badge-positive"
    assert get_sentiment_badge_class("negative") == "badge-negative"
    assert get_sentiment_badge_class("neutral") == "badge-neutral"
    assert get_sentiment_badge_class("unknown") == "badge-info"

@patch("app.preprocess_text")
@patch("app.analyze_sentiment")
def test_process_user_input(mock_analyze, mock_preprocess, mock_session_state):
    init_session_state()
    
    mock_preprocess.return_value = "where is my order"
    mock_analyze.return_value = {"label": "neutral", "confidence": 95.0}
    
    with patch("app.st.chat_message"), patch("app.st.spinner"):
        process_user_input("Where is my order?")
        
    assert len(mock_session_state["messages"]) == 2
    assert mock_session_state["messages"][0]["role"] == "user"
    assert mock_session_state["messages"][1]["role"] == "assistant"
    assert mock_session_state["stats"]["neutral"] == 1
    assert 95.0 in mock_session_state["stats"]["confidences"]

def test_process_user_input_empty(mock_session_state):
    init_session_state()
    with patch("app.st.warning") as mock_warning:
        process_user_input("   ")
        assert mock_warning.called

@patch("app.st.rerun")
@patch("app.process_user_input")
def test_main_app_flow(mock_process, mock_rerun, mock_session_state):
    init_session_state()
    # Simulate a user entering text
    with patch("app.st.chat_input", return_value="Test input"):
        try:
            main()
        except Exception:
            pass
    assert mock_process.called
    assert mock_rerun.called
