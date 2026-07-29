import pytest
import json
from app import get_export_data

@pytest.fixture
def sample_messages(mock_session_state):
    """Provide a standard set of messages for export tests."""
    mock_session_state["messages"] = [
        {"role": "user", "content": "hi", "timestamp": "12:00", "sentiment": "", "confidence": "", "response_time": ""},
        {"role": "assistant", "content": "hello", "timestamp": "12:01", "sentiment": "neutral", "confidence": "99", "response_time": "0.1s"}
    ]
    return mock_session_state

def test_csv_export(sample_messages):
    csv_data = get_export_data("csv")
    lines = csv_data.strip().split("\r\n")
    if len(lines) == 1:
        lines = csv_data.strip().split("\n")
    
    assert len(lines) == 3
    assert lines[0] == "Timestamp,Role,Message,Sentiment,Confidence,Response Time"
    assert lines[1] == "12:00,user,hi,,,"
    assert lines[2] == "12:01,assistant,hello,neutral,99,0.1s"

def test_json_export(sample_messages):
    json_data = get_export_data("json")
    parsed = json.loads(json_data)
    assert isinstance(parsed, list)
    assert len(parsed) == 2
    assert parsed[0]["role"] == "user"
    assert parsed[1]["role"] == "assistant"

def test_txt_export(sample_messages):
    txt_data = get_export_data("txt")
    assert "[12:00] USER:" in txt_data
    assert "Message: hi" in txt_data
    assert "[12:01] ASSISTANT:" in txt_data
    assert "Message: hello" in txt_data
    assert "Sentiment: neutral | Confidence: 99%" in txt_data
