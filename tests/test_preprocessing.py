import pytest
from preprocessing import preprocess_text

@pytest.mark.parametrize("input_text, expected", [
    ("HELLO WORLD", "hello world"),
    ("Click here http://example.com and www.test.com", "click here and"),
    ("Hello @user and @admin", "hello and"),
    ("Happy 😀 face", "happy face"),
    ("I love #python and #AI", "i love python and ai"),
    ("Too    many     spaces", "too many spaces"),
    ("", ""),
    ("   ", ""),
    ("Café", "café"),
    ("Hello Bonjour Hola", "hello bonjour hola"),
    ("Order 12345", "order 12345"),
    ("hello!@#$%^&*()", "hello"),
    ("😀😁😂", ""),
    ("http://test.com", ""),
    ("@admin", "")
])
def test_preprocessing_cases(input_text, expected):
    """Test all preprocessing edge cases and expected behaviors."""
    assert preprocess_text(input_text) == expected

def test_long_string():
    """Verify preprocessing handles large text blocks."""
    long_text = "word " * 1000
    expected = "word " * 999 + "word"
    assert preprocess_text(long_text) == expected

def test_none_values():
    """Verify that None values raise the expected TypeError."""
    with pytest.raises(TypeError):
        preprocess_text(None)
