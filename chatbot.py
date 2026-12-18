"""
FAQ matching logic (CodeAlpha AI Internship - Task 2).

Steps:
1. Clean the text with NLTK (lowercase, tokenize, drop stopwords, stem)
2. Turn every FAQ (question + keywords) into a TF-IDF vector
3. Compare the user's question with each FAQ using cosine similarity
4. Return the answer of the closest one (if it is close enough)
"""

import json
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# download needed NLTK data once (does nothing if already present)
for pkg in ["punkt", "punkt_tab", "stopwords"]:
    nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def preprocess(text):
    """Lowercase, remove punctuation and stopwords, then stem.
    Stemming makes 'open', 'opening' and 'opens' all become 'open'."""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)
    tokens = [STEMMER.stem(t) for t in tokens if t not in STOP_WORDS]
    return " ".join(tokens)


class FAQBot:
    def __init__(self, faq_path="faqs.json", threshold=0.15):
        with open(faq_path, encoding="utf-8") as f:
            self.faqs = json.load(f)
        self.threshold = threshold

        # each FAQ is matched on its question PLUS its keywords, so people
        # who phrase things differently still land on the right answer
        documents = [
            preprocess(item["question"] + " " + item.get("keywords", ""))
            for item in self.faqs
        ]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.faq_vectors = self.vectorizer.fit_transform(documents)

    def get_answer(self, user_question):
        cleaned = preprocess(user_question)
        if not cleaned:
            return "Could you rephrase that? I didn't catch it.", 0.0

        user_vector = self.vectorizer.transform([cleaned])
        scores = cosine_similarity(user_vector, self.faq_vectors)[0]
        best = scores.argmax()

        if scores[best] < self.threshold:
            return ("Sorry, I couldn't find an answer to that. "
                    "Try asking in a different way or contact support."), float(scores[best])
        return self.faqs[best]["answer"], float(scores[best])


if __name__ == "__main__":
    # quick terminal version
    bot = FAQBot()
    print("FAQ Bot ready. Type 'quit' to exit.")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        answer, _ = bot.get_answer(q)
        print("Bot:", answer)
