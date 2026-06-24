from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    groq_api_key: str = ""
    openai_api_key: str = ""
    llm_model: str = "llama-3.3-70b-versatile"
    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    bm25_weight: float = 0.6
    vector_weight: float = 0.4
    top_k_initial: int = 50
    top_k_reranked: int = 5

    min_answer_recall: float = 0.4
    min_citation_precision: float = 0.6
    max_latency_p95_ms: float = 5000.0
    max_cost_per_request: float = 0.05

    otel_service_name: str = "ask-my-docs-rag"
    otel_exporter_otlp_endpoint: str = "http://localhost:4317"
    enable_tracing: bool = True

    chunk_size: int = 150
    chunk_overlap: int = 20
    data_path: str = "ai_tools.json"
    index_path: str = "data/faiss_index.bin"
    doc_store_path: str = "data/doc_store.jsonl"
    eval_results_path: str = "data/eval_results.jsonl"

    groq_model: str = "llama-3.3-70b-versatile"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
