import pytest
from unittest.mock import patch, MagicMock
import runpy

@patch("download_dataset.load_dataset")
def test_download_dataset_script(mock_load):
    """Verify download_dataset.py script runs."""
    mock_dataset = MagicMock()
    mock_dataset.__getitem__.return_value = ["mock_data"]
    mock_load.return_value = mock_dataset
    
    with patch("builtins.print") as mock_print:
        runpy.run_path("download_dataset.py")
        
    assert mock_load.called
    assert mock_print.called
