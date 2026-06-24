import json
import re
from groq import Groq
from typing import List, Dict
from src.ingestion import Document
from config.settings import settings


class Generator:
    def __init__(self):
        self.client = Groq(api_key=settings.groq_api_key)

    def generate(self, query: str, docs: List[tuple[Document, float]]) -> dict:
        context_parts = []
        for i, (doc, score) in enumerate(docs):
            entry = f"[{i+1}] {doc.text}\n   Source: {doc.metadata.get('tool_name', 'Unknown')} (Rank #{doc.metadata.get('rank', 'N/A')})"
            context_parts.append(entry)

        context = "\n\n".join(context_parts)

        system_prompt = (
            "You are a precise AI assistant that answers questions exclusively from the provided context above. "
            "Rules:\n"
            "1. ONLY use information from the [N] tagged sources above.\n"
            "2. Cite sources with [N] after each claim. Example: 'ChatGPT has a 4.8 rating [1].'\n"
            "3. CRITICAL: Only cite a source if you actually used its information in your answer. "
            "If you did not use a source's information, do NOT include it in your citations.\n"
            "4. Your Sources section at the end must list ONLY the sources you actually cited with [N].\n"
            "5. If the context does not contain the answer, say 'I cannot find this information in the provided documents.'\n"
            "6. Do NOT use external knowledge. Every factual claim must have a citation."
        )

        user_prompt = f"""Context:
{context}

Question: {query}

Answer with citations using [N] format. End with a Sources section listing the numbered references."""

        response = self.client.chat.completions.create(
            model=settings.groq_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.01,
            max_tokens=1024,
        )

        answer = response.choices[0].message.content

        citations = self._extract_citations(answer, docs)

        return {
            "query": query,
            "answer": answer,
            "citations": citations,
            "context_docs": [
                {
                    "id": d.id,
                    "tool_name": d.metadata.get("tool_name"),
                    "rank": d.metadata.get("rank"),
                    "score": s,
                }
                for d, s in docs
            ],
            "usage": {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
        }

    def _extract_citations(self, answer: str, docs: List[tuple[Document, float]]) -> List[Dict]:
        refs = re.findall(r'\[(\d+)\]', answer)
        seen = set()
        citations = []
        for ref in refs:
            idx = int(ref) - 1
            if idx not in seen and 0 <= idx < len(docs):
                doc, _ = docs[idx]
                citations.append({
                    "number": int(ref),
                    "tool_name": doc.metadata.get("tool_name"),
                    "rank": doc.metadata.get("rank"),
                    "text_snippet": doc.text[:200],
                })
                seen.add(idx)
        return citations
