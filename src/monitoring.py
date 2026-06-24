import time
import json
import statistics
import os
from datetime import datetime
from typing import Dict, List, Optional
from collections import defaultdict
from dataclasses import dataclass, field, asdict


@dataclass
class Span:
    name: str
    start: float
    end: Optional[float] = None
    attributes: Dict = field(default_factory=dict)

    def close(self):
        self.end = time.monotonic()

    @property
    def duration_ms(self) -> float:
        end = self.end or time.monotonic()
        return (end - self.start) * 1000


@dataclass
class Trace:
    trace_id: str
    query: str
    spans: List[Span] = field(default_factory=list)
    start: float = field(default_factory=time.monotonic)

    def add_span(self, name: str, attrs: Dict = None) -> Span:
        span = Span(name=name, start=time.monotonic(), attributes=attrs or {})
        self.spans.append(span)
        return span

    @property
    def total_duration_ms(self) -> float:
        return (time.monotonic() - self.start) * 1000

    def to_dict(self) -> Dict:
        return {
            "trace_id": self.trace_id,
            "query": self.query,
            "total_duration_ms": self.total_duration_ms,
            "spans": [
                {
                    "name": s.name,
                    "duration_ms": s.duration_ms,
                    "attributes": s.attributes,
                }
                for s in self.spans
            ],
        }


class MetricsCollector:
    def __init__(self, output_path: str = "data/metrics.jsonl"):
        self.output_path = output_path
        self._latencies: List[float] = []
        self._costs: List[float] = []
        self._traces: List[Trace] = []
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    def record_request(self, trace: Trace, cost: float):
        self._latencies.append(trace.total_duration_ms)
        self._costs.append(cost)
        self._traces.append(trace)
        with open(self.output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"trace": trace.to_dict(), "cost": cost, "timestamp": datetime.utcnow().isoformat()}, ensure_ascii=False) + "\n")

    @property
    def p50_latency_ms(self) -> float:
        return statistics.median(self._latencies) if self._latencies else 0.0

    @property
    def p95_latency_ms(self) -> float:
        if not self._latencies:
            return 0.0
        sorted_l = sorted(self._latencies)
        idx = int(len(sorted_l) * 0.95)
        return sorted_l[min(idx, len(sorted_l) - 1)]

    @property
    def avg_cost_per_request(self) -> float:
        return statistics.mean(self._costs) if self._costs else 0.0

    @property
    def total_cost(self) -> float:
        return sum(self._costs)

    @property
    def request_count(self) -> int:
        return len(self._latencies)

    def summary(self) -> Dict:
        return {
            "request_count": self.request_count,
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "avg_cost_per_request": round(self.avg_cost_per_request, 5),
            "total_cost": round(self.total_cost, 5),
        }


_collector = MetricsCollector()


def get_collector() -> MetricsCollector:
    return _collector
