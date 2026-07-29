import pytest
from unittest.mock import patch, MagicMock
import runpy

@patch("evaluation.plt.show")
@patch("evaluation.load_dataset")
def test_evaluation_script(mock_load_dataset, mock_show):
    """Verify evaluation.py runs correctly with a mocked dataset to avoid massive downloads."""
    mock_dataset = MagicMock()
    # Provide a tiny mocked dataset
    mock_dataset["test"].select.return_value = [
        {"text": "I love this!", "label": 2},
        {"text": "This is okay.", "label": 1},
        {"text": "I hate this.", "label": 0}
    ]
    mock_load_dataset.return_value = mock_dataset
    
    with patch("builtins.print") as mock_print:
        runpy.run_path("evaluation.py")
        
    assert mock_load_dataset.called
    assert mock_show.called
    assert mock_print.called
