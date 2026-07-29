# Installation Guide

Follow these steps to set up and run the Sentiment Aware Customer Support Chatbot locally.

## Prerequisites

- **Python**: Version 3.9, 3.10, or 3.11 is required.
- **Pip**: The default Python package installer should be upgraded to the latest version.
- **Git**: Installed for cloning the repository.

---

## 1. Setup Virtual Environment

It is highly recommended to isolate your dependencies using a virtual environment.

### On macOS / Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

### On Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

---

## 2. Install Package Dependencies

Once the environment is active, install the required packages:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 3. Verify Hardware Acceleration (Optional)

PyTorch is utilized for inference. If you have an active NVIDIA GPU, verify that PyTorch is configured to leverage CUDA:

```python
import torch
print("CUDA Available:", torch.cuda.is_available())
```
If CUDA is not available, the model will run on the CPU automatically.

---

## 4. Run the App

Launch the application:

```bash
streamlit run app.py
```
This will open the web dashboard in your default browser at `http://localhost:8501`.
