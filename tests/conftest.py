import pytest
import os
import shutil
from unittest.mock import patch
import streamlit as st
import time

@pytest.fixture(scope="session", autouse=True)
def setup_test_environment(tmp_path_factory):
    """Setup any necessary test files and directories using session-scoped tmp directory."""
    os.makedirs("data", exist_ok=True)
    if not os.path.exists("data/faq.csv"):
        with open("data/faq.csv", "w", encoding="utf-8") as f:
            f.write("question,answer\n")
            f.write("Where is my order?,Your order is on the way.\n")
            f.write("What are your business hours?,We are open 24/7.\n")
            
    os.makedirs("logs", exist_ok=True)
    yield
    
    # Optional teardown: keeping logs for inspection, or remove if needed

@pytest.fixture
def mock_session_state():
    """Mock Streamlit session state for testing."""
    state = {}
    with patch.object(st, 'session_state', state):
        yield state

@pytest.fixture
def tmp_logs_dir(tmp_path, monkeypatch):
    """Isolate logging to a temporary directory."""
    monkeypatch.chdir(tmp_path)
    os.makedirs("logs", exist_ok=True)
    return tmp_path
