# Deployment Guide

Detailed steps to host the Sentiment Aware Customer Support Chatbot on cloud servers.

---

## Option 1: Streamlit Community Cloud (Recommended)

Streamlit provides free cloud hosting for public GitHub repositories.

### Steps:
1. Push your code to GitHub.
2. Visit [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. Click **New app**, then paste your repository URL.
4. Select the branch (`main`) and the main file path (`app.py`).
5. Click **Deploy!** The cloud service automatically reads `requirements.txt` and starts your app.

---

## Option 2: Docker Containers

Host the app on AWS, GCP, or Azure using Docker containers.

### 1. Create a `Dockerfile`:
```dockerfile
FROM python:3.9-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    software-properties-common \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### 2. Build and Run:
```bash
docker build -t sentiment-chatbot .
docker run -p 8501:8501 sentiment-chatbot
```
Now access the live chatbot container at `http://your-server-ip:8501`.
