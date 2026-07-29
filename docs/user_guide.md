# User Guide

This guide details how to interact with the Sentiment Aware Customer Support Chatbot and utilize its full features.

---

## 💬 The Chat Screen

1. **Ask a Question**: Type a customer support question in the chat input bar at the bottom.
2. **Real-time Feedback**: The chatbot will analyze your sentence, retrieve the matching answer from `faq.csv` if it exists, and prepend an emotional tone response matching your sentiment.
3. **Sentiment Cards**: Under each bot reply, look at the **Sentiment Badge** (Positive, Neutral, Negative) and the **Confidence score** (displayed as a percentage).

---

## 📊 Analytics & Performance Panel

Located on the **Sidebar**:
* **Key Metrics**: View the session duration, total user and assistant messages, and average confidence score of the session.
* **Sentiment Counts**: Live counting of positive, neutral, and negative customer queries in the current session.
* **Charts**: Switch between **Pie Chart** and **Bar Chart** tabs to visualize the live sentiment distribution.

---

## 💾 Exporting and Clearing Logs

* **Export Formats**: Scroll down on the Chat tab to find the `Export Chat Logs` expander. Download your chat history as **CSV**, **JSON**, or **TXT** files.
* **Clear Chat**: Click the red **Clear Chat** button at the bottom of the sidebar to clear session history and reset the live dashboard analytics.

---

## 📊 Benchmarking & Architecture Tabs

* **Model Evaluation**: Switch to the "Model Evaluation" tab in the main layout. This displays accuracy, precision, recall, and F1 scores, along with an interactive confusion matrix chart.
* **Architecture**: View the project's Sankey data flow diagram and read the description of the components.
