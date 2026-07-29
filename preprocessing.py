import re

def preprocess_text(text):
    if text is None:
        raise TypeError("Input text cannot be None")
        
    # Convert to lowercase
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove @mentions
    text = re.sub(r"@\w+", "", text)

    # Remove hashtags (# but keep the word)
    text = re.sub(r"#", "", text)

    # Remove punctuation
    text = re.sub(r"[^\w\s]", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


if __name__ == "__main__":
    sample = input("Enter a message: ")

    cleaned = preprocess_text(sample)

    print("\nOriginal:")
    print(sample)

    print("\nCleaned:")
    print(cleaned)