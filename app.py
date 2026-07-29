import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import csv
import io
import os
import time
import json
import uuid

from preprocessing import preprocess_text
from sentiment_model import analyze_sentiment
from faq_engine import FAQEngine
from response_engine import generate_response

# ------------------------------------------------------------------------------
# 1. Application Configuration
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Sentiment Aware Customer Support Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------------------------
# 2. Custom CSS Injection (Theme-Aware using CSS variables)
# ------------------------------------------------------------------------------
def inject_custom_css():
    st.markdown("""
        <style>
        /* General background and typography using Streamlit variables */
        .stApp {
            background-color: var(--background-color);
            color: var(--text-color);
            font-family: 'Inter', sans-serif;
        }
        
        /* Metric Cards adaptive styling */
        div[data-testid="stMetric"] {
            background-color: var(--secondary-background-color);
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.15);
            border: 1px solid rgba(128, 128, 128, 0.2);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 12px rgba(0,0,0,0.2);
        }
        
        div[data-testid="stMetricValue"] {
            font-size: 2rem;
            color: var(--primary-color);
            font-weight: 800;
        }
        
        /* Assistant card with adaptive styling */
        .assistant-card {
            background-color: var(--secondary-background-color);
            color: var(--text-color);
            border-radius: 12px;
            padding: 18px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            border-left: 5px solid var(--primary-color);
            border-top: 1px solid rgba(128, 128, 128, 0.15);
            border-right: 1px solid rgba(128, 128, 128, 0.15);
            border-bottom: 1px solid rgba(128, 128, 128, 0.15);
            margin-bottom: 15px;
            line-height: 1.6;
        }
        
        /* Badges for sentiment and confidence */
        .badge {
            display: inline-block;
            padding: 0.35em 0.65em;
            font-size: 0.85em;
            font-weight: 700;
            line-height: 1;
            text-align: center;
            white-space: nowrap;
            vertical-align: baseline;
            border-radius: 0.25rem;
            margin-right: 8px;
            color: #ffffff !important;
        }
        
        .badge-positive { background-color: #2e7d32; }
        .badge-neutral { background-color: #ef6c00; }
        .badge-negative { background-color: #c62828; }
        .badge-info { background-color: #1565c0; }
        
        /* Custom Footer with theme-aware styling */
        .custom-footer {
            text-align: center;
            color: var(--text-color);
            opacity: 0.7;
            font-size: 0.85rem;
            padding: 25px 0;
            border-top: 1px solid rgba(128, 128, 128, 0.2);
            margin-top: 50px;
            line-height: 1.5;
        }
        
        /* Custom scrollbar adjustments */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        ::-webkit-scrollbar-track {
            background: rgba(0, 0, 0, 0.05);
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(128, 128, 128, 0.3);
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(128, 128, 128, 0.5);
        }
        </style>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 3. Initialization and State Management
# ------------------------------------------------------------------------------
@st.cache_resource
def load_faq_engine():
    """Load FAQEngine once and cache it for performance."""
    return FAQEngine()

try:
    faq = load_faq_engine()
except Exception as e:
    st.error(f"Failed to load FAQ Engine: {e}")
    faq = None

def init_session_state():
    """Initialize session state variables."""
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = str(uuid.uuid4())
        
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    
    if "stats" not in st.session_state:
        st.session_state["stats"] = {
            "positive": 0,
            "neutral": 0,
            "negative": 0,
            "confidences": [],
            "inference_times": []
        }

    if "chat_started" not in st.session_state:
        st.session_state["chat_started"] = False
        
    if "start_time" not in st.session_state:
        st.session_state["start_time"] = time.time()

init_session_state()

# ------------------------------------------------------------------------------
# 4. Helper Functions (Logging, Export, Reset)
# ------------------------------------------------------------------------------
def clear_chat():
    """Reset all chat history and statistics."""
    st.session_state["session_id"] = str(uuid.uuid4())
    st.session_state["messages"] = []
    st.session_state["stats"] = {
        "positive": 0,
        "neutral": 0,
        "negative": 0,
        "confidences": [],
        "inference_times": []
    }
    st.session_state["chat_started"] = False
    st.session_state["start_time"] = time.time()

def log_conversation_to_file(session_id: str, timestamp: str, role: str, 
                             original_msg: str, cleaned_msg: str, sentiment: str, 
                             confidence: str, response_time: str, response: str):
    """Extend logging to store detailed metrics without overwriting."""
    try:
        os.makedirs("logs", exist_ok=True)
        log_file = "logs/chat_history.csv"
        file_exists = os.path.isfile(log_file)
        
        with open(log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "Session ID", "Timestamp", "Role", "Original Message", 
                    "Cleaned Message", "Detected Sentiment", "Confidence", 
                    "Response Time", "Generated Response"
                ])
            writer.writerow([
                session_id, timestamp, role, original_msg, cleaned_msg, 
                sentiment, confidence, response_time, response
            ])
    except Exception as e:
        st.warning(f"Failed to log conversation to file: {e}")

def get_export_data(format_type="csv") -> str:
    """Generate export data in requested format."""
    messages = st.session_state["messages"]
    
    if format_type == "csv":
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["Timestamp", "Role", "Message", "Sentiment", "Confidence", "Response Time"])
        for msg in messages:
            writer.writerow([
                msg.get("timestamp", ""), msg.get("role", ""), msg.get("content", ""),
                msg.get("sentiment", ""), msg.get("confidence", ""), msg.get("response_time", "")
            ])
        return output.getvalue()
        
    elif format_type == "json":
        return json.dumps(messages, indent=4)
        
    elif format_type == "txt" or format_type == "md":
        lines = []
        for msg in messages:
            lines.append(f"[{msg.get('timestamp', '')}] {msg.get('role', '').upper()}:")
            lines.append(f"Message: {msg.get('content', '')}")
            if msg.get("role") == "assistant":
                lines.append(f"Sentiment: {msg.get('sentiment', '')} | Confidence: {msg.get('confidence', '')}%")
            lines.append("-" * 40)
        return "\n".join(lines)
    return ""

def get_sentiment_badge_class(sentiment: str) -> str:
    if sentiment == "positive": return "badge-positive"
    if sentiment == "negative": return "badge-negative"
    if sentiment == "neutral": return "badge-neutral"
    return "badge-info"

# ------------------------------------------------------------------------------
# 5. Model Evaluation (Cached)
# ------------------------------------------------------------------------------
@st.cache_data
def run_model_evaluation():
    """Runs an evaluation over the TweetEval dataset (first 100 samples) and caches it."""
    try:
        from datasets import load_dataset
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
        dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")
        test_data = dataset["test"].select(range(100))  # Limited for app performance
        
        label_map = {"negative": 0, "neutral": 1, "positive": 2}
        true_labels, predicted_labels = [], []
        
        for sample in test_data:
            text = sample["text"]
            true_label = sample["label"]
            prediction = analyze_sentiment(text)
            predicted_label = label_map[prediction["label"].lower()]
            true_labels.append(true_label)
            predicted_labels.append(predicted_label)
            
        accuracy = accuracy_score(true_labels, predicted_labels)
        precision = precision_score(true_labels, predicted_labels, average="weighted", zero_division=0)
        recall = recall_score(true_labels, predicted_labels, average="weighted", zero_division=0)
        f1 = f1_score(true_labels, predicted_labels, average="weighted", zero_division=0)
        cm = confusion_matrix(true_labels, predicted_labels)
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "cm": cm.tolist()
        }
    except Exception as e:
        return None

# ------------------------------------------------------------------------------
# 6. Sidebar & Header Rendering
# ------------------------------------------------------------------------------
def render_sidebar():
    """Render the sidebar with detailed model info, metrics, and system status."""
    with st.sidebar:
        st.markdown("### 🏢 Acme Corp Support")
        
        # 1. AI Model Information
        with st.expander("🧠 AI Model Information", expanded=True):
            st.markdown("**Model Name:**\n`cardiffnlp/twitter-roberta-base-sentiment-latest`")
            st.markdown("**Model Type:** RoBERTa Transformer")
            st.markdown("**Task:** Sentiment Classification")
            st.markdown("**Version:** Production v1.0")
            st.markdown("**Dataset:** TweetEval")
            st.markdown("**Inference Device:** CPU/GPU Auto")
            st.markdown("**Knowledge Base:** FAQ.csv")
            st.success("🟢 System Status: Online")
            
        # 2. Performance Dashboard
        stats = st.session_state["stats"]
        total_messages = len(st.session_state["messages"])
        user_msgs = sum(1 for m in st.session_state["messages"] if m["role"] == "user")
        bot_msgs = sum(1 for m in st.session_state["messages"] if m["role"] == "assistant")
        duration_minutes = (time.time() - st.session_state["start_time"]) / 60
        msgs_per_min = total_messages / duration_minutes if duration_minutes > 0 else 0
        
        avg_conf = sum(stats["confidences"]) / len(stats["confidences"]) if stats["confidences"] else 0.0
        avg_inf_time = sum(stats["inference_times"]) / len(stats["inference_times"]) if stats["inference_times"] else 0.0

        with st.expander("⚡ Performance Metrics", expanded=True):
            st.metric("Session Duration", f"{duration_minutes:.2f} m")
            st.metric("Avg Response Time", f"{avg_inf_time:.3f} s")
            st.metric("Msgs Per Minute", f"{msgs_per_min:.1f}")
            st.metric("Average Confidence", f"{avg_conf:.1f}%")
            col1, col2 = st.columns(2)
            col1.metric("User Msgs", user_msgs)
            col2.metric("Bot Msgs", bot_msgs)
            
        # 3. Analytics Dashboard
        with st.expander("📊 Sentiment Analytics", expanded=False):
            total_responses = stats["positive"] + stats["neutral"] + stats["negative"]
            st.metric("Positive", stats["positive"])
            st.metric("Neutral", stats["neutral"])
            st.metric("Negative", stats["negative"])
            
            if total_responses > 0:
                sentiment_data = pd.DataFrame({
                    "Sentiment": ["Positive", "Neutral", "Negative"],
                    "Count": [stats["positive"], stats["neutral"], stats["negative"]]
                })
                color_map = {"Positive": "#2e7d32", "Neutral": "#ef6c00", "Negative": "#c62828"}
                pie_chart = px.pie(sentiment_data, values="Count", names="Sentiment", 
                                   color="Sentiment", color_discrete_map=color_map, hole=0.4)
                pie_chart.update_layout(margin=dict(t=10, b=10, l=10, r=10))
                st.plotly_chart(pie_chart, use_container_width=True, theme="streamlit")
                
        # 4. System Information
        with st.expander("💻 System Information", expanded=False):
            st.markdown(f"**Python Version:** 3.x")
            st.markdown(f"**Streamlit Version:** {st.__version__}")
            st.markdown(f"**Pandas Version:** {pd.__version__}")
            st.markdown(f"**Current Time:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        st.divider()
        st.button("🗑️ Clear Chat", on_click=clear_chat, use_container_width=True, type="primary")

# ------------------------------------------------------------------------------
# 7. Main Tabs Content
# ------------------------------------------------------------------------------
def render_welcome_screen():
    st.markdown("## 👋 Welcome to Sentiment Aware Customer Support!")
    st.write("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.info("**Try asking:**\n\n"
                "• Where is my order?\n"
                "• What are your business hours?\n"
                "• I forgot my password.\n"
                "• I love your customer service.")
    with col2:
        st.success("**Features:**\n\n"
                   "• **Sentiment Detection:** Powered by Transformers.\n"
                   "• **FAQ Search:** Uses TF-IDF & Cosine Similarity.\n"
                   "• **Analytics:** Real-time metrics & Plotly charts.\n"
                   "• **Confidence Score:** AI confidence visibility.")

def render_assistant_message(msg: dict):
    sentiment = msg.get("sentiment", "unknown")
    badge_class = get_sentiment_badge_class(sentiment)
    
    st.markdown(f"""
        <div class="assistant-card">
            <div>{msg['content']}</div>
            <div style="margin-top: 10px;">
                <span class="badge {badge_class}">Sentiment: {sentiment.capitalize()}</span>
                <span class="badge badge-info">Confidence: {msg.get('confidence', 0)}%</span>
                <span style="font-size: 0.8em; color: gray; margin-left: 10px;">🕒 {msg.get('timestamp', '')} | ⚡ {msg.get('response_time', '')}</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

def render_about_page():
    st.markdown("### ℹ️ About the Project")
    st.write("**Objective:** Detect customer sentiment and provide appropriate automated responses.")
    st.write("**Features:** Real-time NLP, Sentiment Analysis, TF-IDF FAQ Retrieval, Streamlit UI.")
    st.write("**Technologies Used:** Python, Streamlit, HuggingFace Transformers (RoBERTa), Pandas, Plotly, Scikit-learn.")
    st.write("**Author:** Developed for AI Internship Project")
    st.write("**Version:** 1.0 Production")

def render_architecture_page():
    st.markdown("### 🏗️ Project Architecture")
    st.markdown("""
    **Complete Workflow:**
    
    1. **User** input via Streamlit UI
    2. **Text Preprocessing** (Regex cleaning, lowering)
    3. **RoBERTa Sentiment Model** (Detects pos/neu/neg & confidence)
    4. **FAQ Retrieval** (TF-IDF & Cosine Similarity)
    5. **Response Engine** (Formats answer based on sentiment)
    6. **Analytics Dashboard** (Live Plotly charts & metrics)
    7. **Logging & Export** (CSV/JSON/TXT history tracking)
    """)
    
    fig = go.Figure(data=[go.Sankey(
        node = dict(
          pad = 15,
          thickness = 20,
          line = dict(color = "black", width = 0.5),
          label = ["User", "Streamlit UI", "Preprocessing", "Sentiment Model", "FAQ Engine", "Response Engine", "Logging/Export"],
          color = "blue"
        ),
        link = dict(
          source = [0, 1, 2, 2, 3, 4, 5, 5],
          target = [1, 2, 3, 4, 5, 5, 1, 6],
          value = [1, 1, 1, 1, 1, 1, 1, 1]
        )
    )])
    fig.update_layout(title_text="Data Flow Diagram", font_size=10)
    st.plotly_chart(fig, use_container_width=True, theme="streamlit")

def render_evaluation_page():
    st.markdown("### 📊 Model Evaluation")
    eval_results = run_model_evaluation()
    
    if eval_results:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{eval_results['accuracy']:.4f}")
        col2.metric("Precision", f"{eval_results['precision']:.4f}")
        col3.metric("Recall", f"{eval_results['recall']:.4f}")
        col4.metric("F1 Score", f"{eval_results['f1']:.4f}")
        
        st.markdown("#### Confusion Matrix")
        labels = ["Negative", "Neutral", "Positive"]
        cm_df = pd.DataFrame(eval_results["cm"], index=labels, columns=labels)
        fig = px.imshow(cm_df, text_auto=True, labels=dict(x="Predicted", y="True Label"))
        st.plotly_chart(fig, use_container_width=True, theme="streamlit")
    else:
        st.warning("Evaluation could not be completed or is running. Please check logs.")

# ------------------------------------------------------------------------------
# 8. Main Application Logic
# ------------------------------------------------------------------------------
def process_user_input(prompt: str):
    """Process new user input, measure performance, log, and update state."""
    start_inference = time.time()
    user_time = datetime.now().strftime("%H:%M:%S")
    
    st.session_state["chat_started"] = True
    session_id = st.session_state["session_id"]
    
    # Store user message
    st.session_state["messages"].append({
        "role": "user",
        "content": prompt,
        "timestamp": user_time,
    })
    
    try:
        cleaned_text = preprocess_text(prompt)
        sentiment_result = analyze_sentiment(cleaned_text)
        sentiment_label = sentiment_result["label"]
        confidence = sentiment_result["confidence"]
        sentiment_key = sentiment_label.lower()
        
        # FAQ logic
        answer = faq.get_answer(cleaned_text) if faq else None
        if answer is None:
            answer = "I'm sorry, I couldn't find a matching answer in the knowledge base. Please contact customer support."
            
        response = generate_response(sentiment_key, answer)
        end_inference = time.time()
        inference_time = end_inference - start_inference
        inf_str = f"{inference_time:.3f}s"
        
        # Update Stats immediately
        if sentiment_key in st.session_state["stats"]:
            st.session_state["stats"][sentiment_key] += 1
        st.session_state["stats"]["confidences"].append(confidence)
        st.session_state["stats"]["inference_times"].append(inference_time)
        
        current_time = datetime.now().strftime("%H:%M:%S")
        msg_data = {
            "role": "assistant",
            "content": response,
            "timestamp": current_time,
            "sentiment": sentiment_key,
            "confidence": confidence,
            "response_time": inf_str
        }
        
        st.session_state["messages"].append(msg_data)
        
        # Extended Logging
        log_conversation_to_file(session_id, current_time, "user", prompt, cleaned_text, "", "", "", "")
        log_conversation_to_file(session_id, current_time, "assistant", response, response, sentiment_key, str(confidence), inf_str, response)
        
    except Exception as e:
        st.error(f"An error occurred while processing your request: {e}")

def main():
    """Main execution flow respecting user preferred application flow."""
    inject_custom_css()

    st.title("🤖 Sentiment Aware Customer Support Chatbot")
    
    # Render Tabs
    tab_chat, tab_eval, tab_arch, tab_about = st.tabs([
        "💬 Chat & Dashboard", "📊 Model Evaluation", "🏗️ Architecture", "ℹ️ About"
    ])
    
    with tab_chat:
        chat_container = st.container()
        
        # Render Chat History
        with chat_container:
            if not st.session_state["messages"]:
                render_welcome_screen()
            else:
                for msg in st.session_state["messages"]:
                    if msg.get("role") == "user":
                        with st.chat_message("user", avatar="👤"):
                            st.markdown(msg["content"])
                    else:
                        with st.chat_message("assistant", avatar="🤖"):
                            render_assistant_message(msg)
                            
        # Receive User Input
        if prompt := st.chat_input("How can I help you today?"):
            process_user_input(prompt)
            st.rerun()  # Force rerun so that sidebar & history reflect the new message instantly

        # Data Exports directly in Chat tab under a column
        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("💾 Export Chat Logs"):
            col1, col2, col3 = st.columns(3)
            col1.download_button("Export CSV", get_export_data("csv"), "chat.csv", "text/csv", use_container_width=True)
            col2.download_button("Export JSON", get_export_data("json"), "chat.json", "application/json", use_container_width=True)
            col3.download_button("Export TXT", get_export_data("txt"), "chat.txt", "text/plain", use_container_width=True)

    with tab_eval:
        render_evaluation_page()
        
    with tab_arch:
        render_architecture_page()
        
    with tab_about:
        render_about_page()

    # Render Sidebar After Update (guarantees latest stats)
    render_sidebar()

    # Render Footer
    st.markdown("""
        <div class="custom-footer">
            <strong>Sentiment Aware Customer Support Chatbot</strong><br/>
            Version 1.0<br/>
            Dataset: TweetEval | Model: cardiffnlp/twitter-roberta-base-sentiment-latest | Knowledge Base: FAQ.csv<br/>
            Framework: Python, Streamlit, Transformers, Plotly, Scikit-learn<br/>
            © 2026<br/>
            <em>Developed for AI Internship Project</em>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()