import uuid
import time
from typing import List, Optional

from crewai import Agent, Task, Crew, Process

from src.hybrid_retrieval import HybridRetriever
from src.reranker import Reranker
from src.generator import Generator
from src.monitoring import Trace, get_collector
from config.settings import settings


class RAGCrew:
    def __init__(self, retriever: HybridRetriever, reranker: Reranker, generator: Generator):
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator

        self.retrieval_agent = Agent(
            role="Document Retrieval Specialist",
            goal="Retrieve the most relevant document chunks for a given query using hybrid search.",
            backstory="Expert in information retrieval with BM25 and vector search fusion.",
            allow_delegation=False,
            verbose=False,
        )

        self.rerank_agent = Agent(
            role="Reranking Specialist",
            goal="Rerank retrieved documents to prioritize the most contextually relevant chunks.",
            backstory="Uses cross-encoder models to deeply score query-document relevance.",
            allow_delegation=False,
            verbose=False,
        )

        self.generation_agent = Agent(
            role="Answer Generation Specialist",
            goal="Generate a precise, citation-grounded answer from reranked context.",
            backstory="Expert in faithful summarization with strict citation enforcement.",
            allow_delegation=False,
            verbose=False,
        )

    def ask(self, query: str) -> dict:
        trace = Trace(trace_id=uuid.uuid4().hex[:12], query=query)

        retrieve_span = trace.add_span("hybrid_retrieval")
        docs = self.retriever.search(query)
        retrieve_span.close()
        retrieve_span.attributes["doc_count"] = len(docs)

        rerank_span = trace.add_span("reranking")
        reranked = self.reranker.rerank(query, docs)
        rerank_span.close()
        rerank_span.attributes["reranked_count"] = len(reranked)

        generate_span = trace.add_span("generation")
        result = self.generator.generate(query, reranked)
        generate_span.close()
        generate_span.attributes["input_tokens"] = result["usage"]["input_tokens"]
        generate_span.attributes["output_tokens"] = result["usage"]["output_tokens"]

        # Estimate cost: Groq Mixtral ~$0.27/M input, $0.27/M output
        input_tokens = result["usage"]["input_tokens"]
        output_tokens = result["usage"]["output_tokens"]
        cost = (input_tokens * 0.27 + output_tokens * 0.27) / 1_000_000

        get_collector().record_request(trace, cost)

        return {
            "query": query,
            "answer": result["answer"],
            "citations": result["citations"],
            "context_docs": result["context_docs"],
            "usage": result["usage"],
            "cost": round(cost, 6),
            "latency_ms": round(trace.total_duration_ms, 2),
            "trace_id": trace.trace_id,
        }
