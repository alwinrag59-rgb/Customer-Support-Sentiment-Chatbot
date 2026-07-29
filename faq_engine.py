import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class FAQEngine:

    def __init__(self):

        self.data = pd.read_csv("data/faq.csv")

        # Improved logic: Added stop words to avoid matching generic words like 'how', 'do', 'i'
        self.vectorizer = TfidfVectorizer(stop_words='english')

        self.question_vectors = self.vectorizer.fit_transform(
            self.data["question"]
        )

    def get_answer(self, question):

        if not question or not isinstance(question, str):
            return None

        question_vector = self.vectorizer.transform([question])

        similarity = cosine_similarity(
            question_vector,
            self.question_vectors
        )

        index = similarity.argmax()

        score = similarity[0][index]

        if score < 0.35:
            return None

        return self.data.iloc[index]["answer"]