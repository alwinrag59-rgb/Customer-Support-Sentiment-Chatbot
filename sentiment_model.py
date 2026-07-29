from transformers import pipeline

# Load the sentiment analysis model
classifier = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)

def analyze_sentiment(text):
    result = classifier(text)[0]

    return {
        "label": result["label"],
        "confidence": round(result["score"] * 100, 2)
    }

if __name__ == "__main__":
    while True:
        message = input("\nEnter a message (or type 'exit'): ")

        if message.lower() == "exit":
            break

        sentiment = analyze_sentiment(message)

        print(f"Sentiment : {sentiment['label']}")
        print(f"Confidence: {sentiment['confidence']}%")