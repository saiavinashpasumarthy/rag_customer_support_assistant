"""
Offline TF-IDF Embedding module — no network required.
Drop-in replacement for HuggingFaceEmbeddings when internet is unavailable.
In production, swap this out for HuggingFaceEmbeddings or OpenAIEmbeddings.
"""
import pickle, hashlib, os
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TFIDFVectorStore:
    """
    Simple in-memory vector store using TF-IDF.
    Mimics Chroma's similarity_search_with_score interface.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
        self.documents = []
        self.matrix = None
        self._fitted = False

    def add_documents(self, docs):
        """Add documents (LangChain Document objects or strings)."""
        self.documents = docs
        texts = [d.page_content if hasattr(d, 'page_content') else d for d in docs]
        self.matrix = self.vectorizer.fit_transform(texts)
        self._fitted = True

    def similarity_search_with_score(self, query: str, k: int = 4):
        """Return top-k (doc, score) tuples sorted by similarity."""
        if not self._fitted:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix)[0]
        top_k = np.argsort(scores)[::-1][:k]
        return [(self.documents[i], float(scores[i])) for i in top_k]
