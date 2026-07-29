from preprocessing import preprocess_text
from sentiment_model import analyze_sentiment
from response_engine import generate_response

print("=" * 50)
print("Sentiment Aware Chatbot")
print("Type 'exit' to quit")
print("=" * 50)

while True:

    message = input("\nYou: ")

    if message.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    cleaned = preprocess_text(message)

    result = analyze_sentiment(cleaned)

    reply = generate_response(
        result["label"],
        cleaned
    )

    print(f"\nDetected Sentiment : {result['label']}")
    print(f"Confidence         : {result['confidence']}%")

    print(f"\nChatbot: {reply}")