# Testing Guide

This project includes a comprehensive test framework built using `pytest` to guarantee the stability and correctness of each module.

---

## Configuration

The test suite parameters are configured inside `pytest.ini`.
It enforces a **90% code coverage threshold** via `pytest-cov`, failing the build if the code coverage drops below the limit.

---

## Test Organization

* `test_preprocessing.py`: Validates lowercasing, HTML/URL stripping, punctuation, emoji removal, and edge case regressions.
* `test_sentiment_model.py`: Checks classification outcomes, range constraints on confidence scores, and predictions.
* `test_faq_engine.py`: Tests TF-IDF cosine similarity scores, outlier detection thresholds, and malformed dataset error states.
* `test_response_engine.py`: Tests the formatting of support templates.
* `test_logging.py`: Asserts correct output file creation, table headers, column constraints, and append-only operations.
* `test_export.py`: Confirms exports output correct formats for CSV, JSON, and raw TXT.
* `test_app.py`: Mocks Streamlit configurations to test session initialization and reset flows.
* `test_pipeline.py`: Validates end-to-end user query execution path.
* `test_regression.py`: Protects against edge cases recurring in future releases.

---

## Execution

### Run Tests:
```bash
python -m pytest
```

### Run Verbose:
```bash
python -m pytest -v
```

---

## Report Generation

Running tests automatically creates two files:
1. `test_report.html`: Interactive browser report mapping passed/failed test steps.
2. `coverage_report/`: Directory containing static HTML sheets mapping line-by-line coverage analysis.
