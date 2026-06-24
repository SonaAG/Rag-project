from src.ingestion import load_and_chunk
from src.embeddings import VectorStore
from src.bm25_retriever import BM25Retriever
from src.hybrid_retrieval import HybridRetriever
from src.reranker import Reranker
from src.generator import Generator
from src.crew_rag import RAGCrew


def build_pipeline() -> RAGCrew:
    print("[pipeline] Loading and chunking documents...")
    docs = load_and_chunk()
    print(f"[pipeline] Created {len(docs)} chunks")

    print("[pipeline] Building vector store...")
    vector_store = VectorStore()
    vector_store.build(docs)

    print("[pipeline] Building BM25 retriever...")
    bm25 = BM25Retriever()
    bm25.build(docs)

    print("[pipeline] Creating hybrid retriever...")
    retriever = HybridRetriever(vector_store, bm25)

    print("[pipeline] Loading reranker...")
    reranker = Reranker()

    print("[pipeline] Initializing generator (Groq)...")
    generator = Generator()

    print("[pipeline] Assembling Crew AI RAG crew...")
    crew = RAGCrew(retriever, reranker, generator)

    return crew


def load_pipeline_from_disk() -> RAGCrew:
    print("[pipeline] Loading from disk...")
    docs = load_and_chunk()
    vector_store = VectorStore().load()
    bm25 = BM25Retriever()
    bm25.build(docs)
    retriever = HybridRetriever(vector_store, bm25)
    reranker = Reranker()
    generator = Generator()
    return RAGCrew(retriever, reranker, generator)
