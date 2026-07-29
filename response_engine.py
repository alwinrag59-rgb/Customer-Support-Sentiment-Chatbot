def generate_response(sentiment, answer=None):

    sentiment = sentiment.lower()

    if answer is None:
        answer = (
            "I'm sorry, I couldn't find an answer to your question. "
            "Please contact customer support for further assistance."
        )

    if sentiment == "positive":
        return (
            f"😊 {answer}\n\n"
            "I'm glad you're having a positive experience! "
            "Let me know if I can help with anything else."
        )

    elif sentiment == "negative":
        return (
            f"😔 I'm sorry you're facing this issue.\n\n"
            f"{answer}\n\n"
            "If you still need assistance, I'm here to help."
        )

    elif sentiment == "neutral":
        return (
            f"🙂 {answer}\n\n"
            "Please let me know if you have any other questions."
        )

    return answer