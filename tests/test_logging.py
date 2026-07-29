import pytest
import os
import csv
from app import log_conversation_to_file

def test_csv_creation_and_headers(tmp_logs_dir):
    """Verify logging creates the CSV file with the correct headers and row data."""
    log_conversation_to_file("s1", "12:00", "user", "hi", "hi", "neutral", "90", "0.5s", "resp")
    
    csv_path = tmp_logs_dir / "logs" / "chat_history.csv"
    assert csv_path.exists()
    
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)
        assert len(rows) == 2
        assert rows[0] == ["Session ID", "Timestamp", "Role", "Original Message", "Cleaned Message", "Detected Sentiment", "Confidence", "Response Time", "Generated Response"]
        assert rows[1] == ["s1", "12:00", "user", "hi", "hi", "neutral", "90", "0.5s", "resp"]

def test_append_mode(tmp_logs_dir):
    """Verify logging appends to an existing file instead of overwriting."""
    log_conversation_to_file("s1", "t1", "user", "m1", "m1", "neutral", "90", "0.1s", "r1")
    log_conversation_to_file("s2", "t2", "assistant", "m2", "m2", "positive", "80", "0.2s", "r2")
    
    csv_path = tmp_logs_dir / "logs" / "chat_history.csv"
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        assert len(reader) == 3  # header + 2 rows
        assert reader[1][0] == "s1"
        assert reader[2][0] == "s2"
