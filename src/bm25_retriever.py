from rank_bm25 import BM25Okapi
from typing import List
from src.ingestion import Document
from config.settings import settings


class BM25Retriever:
    def __init__(self):
        self.bm25: BM25Okapi | None = None
        self.docs: List[Document] = []

    def build(self, docs: List[Document]):
        self.docs = docs
        tokenized = [d.text.lower().split() for d in docs]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, k: int = settings.top_k_initial) -> List[tuple[Document, float]]:
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        indexed = [(i, scores[i]) for i in range(len(scores))]
        indexed.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in indexed[:k]:
            results.append((self.docs[idx], float(score)))
        return results
