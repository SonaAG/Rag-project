import numpy as np
import faiss
import json
from typing import List, Optional
from sentence_transformers import SentenceTransformer
from src.ingestion import Document
from config.settings import settings


class VectorStore:
    def __init__(self):
        self.model = SentenceTransformer(settings.embedding_model)
        self.index: Optional[faiss.Index] = None
        self.docs: List[Document] = []
        self.dim = self.model.get_sentence_embedding_dimension()

    def build(self, docs: List[Document]):
        self.docs = docs
        texts = [d.text for d in docs]
        embeddings = self.model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        emb_array = np.array(embeddings, dtype=np.float32)
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(emb_array)
        self._save()

    def search(self, query: str, k: int = settings.top_k_initial) -> List[tuple[Document, float]]:
        q_vec = self.model.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(np.array(q_vec, dtype=np.float32), k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.docs):
                results.append((self.docs[idx], float(score)))
        return results

    def _save(self):
        faiss.write_index(self.index, settings.index_path)
        with open(settings.doc_store_path, "w", encoding="utf-8") as f:
            for doc in self.docs:
                f.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")

    def load(self):
        self.index = faiss.read_index(settings.index_path)
        self.docs = []
        with open(settings.doc_store_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                self.docs.append(Document(**data))
        return self
