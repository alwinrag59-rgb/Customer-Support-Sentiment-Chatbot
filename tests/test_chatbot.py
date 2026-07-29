import pytest
from unittest.mock import patch
import runpy
from io import StringIO
import sys

def test_chatbot_script():
    """Verify chatbot.py executes correctly and handles chat flow."""
    inputs = ["hello", "exit"]
    with patch("builtins.input", side_effect=inputs), patch("sys.stdout", new_callable=StringIO) as mock_stdout:
        runpy.run_path("chatbot.py")
        
    output = mock_stdout.getvalue()
    assert "Sentiment Aware Chatbot" in output
    assert "Goodbye!" in output
