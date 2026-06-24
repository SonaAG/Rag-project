from sentence_transformers import CrossEncoder
from typing import List
from src.ingestion import Document
from config.settings import settings


class Reranker:
    def __init__(self):
        self.model = CrossEncoder(settings.reranker_model)

    def rerank(self, query: str, docs: List[Document], k: int = settings.top_k_reranked) -> List[tuple[Document, float]]:
        pairs = [[query, doc.text] for doc in docs]
        scores = self.model.predict(pairs)
        indexed = list(enumerate(scores))
        indexed.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in indexed[:k]:
            results.append((docs[idx], float(score)))
        return results
