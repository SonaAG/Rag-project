from typing import List, Dict
from src.ingestion import Document
from src.embeddings import VectorStore
from src.bm25_retriever import BM25Retriever
from config.settings import settings


class HybridRetriever:
    def __init__(self, vector_store: VectorStore, bm25: BM25Retriever):
        self.vector_store = vector_store
        self.bm25 = bm25

    def search(self, query: str, k: int = settings.top_k_initial) -> List[Document]:
        vector_results = self.vector_store.search(query, k)
        bm25_results = self.bm25.search(query, k)
        return self._reciprocal_rank_fusion(vector_results, bm25_results, k)

    def _reciprocal_rank_fusion(
        self,
        vector_results: List[tuple[Document, float]],
        bm25_results: List[tuple[Document, float]],
        k: int,
    ) -> List[Document]:
        scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        for rank, (doc, _) in enumerate(vector_results):
            scores[doc.id] = scores.get(doc.id, 0) + settings.vector_weight / (rank + 60)
            doc_map[doc.id] = doc

        for rank, (doc, _) in enumerate(bm25_results):
            scores[doc.id] = scores.get(doc.id, 0) + settings.bm25_weight / (rank + 60)
            doc_map[doc.id] = doc

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_map[doc_id] for doc_id, _ in ranked[:k]]
