import json
import re
from typing import Dict, List, Optional
from dataclasses import dataclass, field, asdict

from rouge_score import rouge_scorer
from bert_score import BERTScorer

from src.crew_rag import RAGCrew
from src.monitoring import get_collector
from config.settings import settings


@dataclass
class EvalSample:
    query: str
    expected_answer: str
    expected_sources: List[str]

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class EvalResult:
    sample: EvalSample
    answer: str
    citations: List[Dict]
    citation_precision: float
    citation_recall: float
    answer_recall: float
    bert_score_f1: float
    latency_ms: float
    cost: float
    passed: bool

    def to_dict(self) -> Dict:
        return asdict(self)


TEST_SUITE: List[EvalSample] = [
    EvalSample(
        query="What is the best rated conversational AI tool?",
        expected_answer="ChatGPT and Claude both have a 4.8 rating",
        expected_sources=["ChatGPT", "Claude"],
    ),
    EvalSample(
        query="What are the agentic capability scores of ChatGPT, Claude, and AutoGPT?",
        expected_answer="ChatGPT (9.5), Claude (9.4), AutoGPT (9.8)",
        expected_sources=["ChatGPT", "Claude", "AutoGPT"],
    ),
    EvalSample(
        query="What is the pricing model for GitHub Copilot?",
        expected_answer="Paid, starting at $10/month",
        expected_sources=["GitHub Copilot"],
    ),
    EvalSample(
        query="What is the pricing model and rating of Stable Diffusion?",
        expected_answer="Stable Diffusion has Free pricing and a 4.4 rating",
        expected_sources=["Stable Diffusion"],
    ),
    EvalSample(
        query="What is the agentic capability score of AutoGPT?",
        expected_answer="AutoGPT has an agentic capability score of 9.8",
        expected_sources=["AutoGPT"],
    ),
]


class Evaluator:
    def __init__(self, rag: RAGCrew):
        self.rag = rag
        self.rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        self.bert = BERTScorer(lang="en", rescale_with_baseline=True)

    def run(self, samples: Optional[List[EvalSample]] = None) -> List[EvalResult]:
        samples = samples or TEST_SUITE
        results = []

        for sample in samples:
            response = self.rag.ask(sample.query)

            answer_recall = self._compute_answer_recall(response["answer"], sample.expected_answer)
            citation_precision, citation_recall = self._compute_citation_metrics(
                response["citations"], sample.expected_sources
            )
            bert_f1 = self._compute_bert_score(response["answer"], sample.expected_answer)

            passed = (
                answer_recall >= settings.min_answer_recall
                and citation_precision >= settings.min_citation_precision
                and response["latency_ms"] <= settings.max_latency_p95_ms
                and response["cost"] <= settings.max_cost_per_request
            )

            results.append(EvalResult(
                sample=sample,
                answer=response["answer"],
                citations=response["citations"],
                citation_precision=round(citation_precision, 3),
                citation_recall=round(citation_recall, 3),
                answer_recall=round(answer_recall, 3),
                bert_score_f1=round(float(bert_f1), 3),
                latency_ms=response["latency_ms"],
                cost=response["cost"],
                passed=passed,
            ))

        self._report(results)
        return results

    def _compute_answer_recall(self, answer: str, expected: str) -> float:
        scores = self.rouge.score(expected, answer)
        return scores["rougeL"].recall

    def _compute_bert_score(self, answer: str, expected: str) -> float:
        P, R, F1 = self.bert.score([answer], [expected])
        return F1.item()

    def _compute_citation_metrics(self, citations: List[Dict], expected_sources: List[str]) -> tuple:
        cited_tools = {c["tool_name"] for c in citations}
        expected_set = set(expected_sources)
        if not cited_tools:
            return 0.0, 0.0
        precision = len(cited_tools & expected_set) / len(cited_tools)
        recall = len(cited_tools & expected_set) / len(expected_set) if expected_set else 1.0
        return precision, recall

    def _report(self, results: List[EvalResult]):
        passed = sum(1 for r in results if r.passed)
        total = len(results)
        print(f"\n{'='*60}")
        print(f"  EVALUATION REPORT: {passed}/{total} tests passed ({passed/total*100:.0f}%)")
        print(f"{'='*60}")

        avg_recall = sum(r.answer_recall for r in results) / total
        avg_cite_prec = sum(r.citation_precision for r in results) / total
        avg_bert = sum(r.bert_score_f1 for r in results) / total
        avg_latency = sum(r.latency_ms for r in results) / total
        avg_cost = sum(r.cost for r in results) / total

        print(f"  Avg Answer Recall:      {avg_recall:.3f}")
        print(f"  Avg Citation Precision: {avg_cite_prec:.3f}")
        print(f"  Avg BERTScore F1:       {avg_bert:.3f}")
        print(f"  Avg Latency:            {avg_latency:.1f}ms")
        print(f"  Avg Cost/Request:       ${avg_cost:.6f}")
        print(f"  P50 Latency:            {get_collector().p50_latency_ms:.1f}ms")
        print(f"  P95 Latency:            {get_collector().p95_latency_ms:.1f}ms")
        print(f"  Total Cost:             ${get_collector().total_cost:.6f}")
        print(f"{'='*60}\n")

        results_path = settings.eval_results_path
        with open(results_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
        print(f"  Results saved to {results_path}")

    def gate_check(self, results: List[EvalResult]) -> bool:
        all_passed = all(r.passed for r in results)
        p95 = get_collector().p95_latency_ms
        cost_ok = get_collector().avg_cost_per_request <= settings.max_cost_per_request
        latency_ok = p95 <= settings.max_latency_p95_ms

        print(f"\n  Regression Gate:")
        print(f"    All tests passed:  {'PASS' if all_passed else 'FAIL'}")
        print(f"    P95 Latency OK:    {'PASS' if latency_ok else 'FAIL'} ({p95:.1f}ms <= {settings.max_latency_p95_ms}ms)")
        print(f"    Avg Cost OK:       {'PASS' if cost_ok else 'FAIL'} (${get_collector().avg_cost_per_request:.5f} <= ${settings.max_cost_per_request})")

        return all_passed and latency_ok and cost_ok
