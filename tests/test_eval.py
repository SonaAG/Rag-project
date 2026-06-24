import pytest
from src.pipeline import load_pipeline_from_disk
from src.evaluation import Evaluator, TEST_SUITE
from src.monitoring import get_collector


@pytest.fixture(scope="session")
def crew():
    return load_pipeline_from_disk()


@pytest.fixture(scope="session")
def evaluator(crew):
    return Evaluator(crew)


def test_all_eval_samples_pass(evaluator):
    results = evaluator.run()
    failures = [r for r in results if not r.passed]
    assert len(failures) == 0, f"{len(failures)} tests failed: {[f.sample.query for f in failures]}"


def test_p95_latency_below_threshold(evaluator):
    results = evaluator.run()
    p95 = get_collector().p95_latency_ms
    from config.settings import settings
    assert p95 <= settings.max_latency_p95_ms, f"P95 latency {p95}ms exceeds {settings.max_latency_p95_ms}ms"


def test_avg_cost_below_threshold(evaluator):
    results = evaluator.run()
    avg_cost = get_collector().avg_cost_per_request
    from config.settings import settings
    assert avg_cost <= settings.max_cost_per_request, f"Avg cost ${avg_cost} exceeds ${settings.max_cost_per_request}"


def test_citation_precision_meets_bar(evaluator):
    results = evaluator.run()
    from config.settings import settings
    for r in results:
        assert r.citation_precision >= settings.min_citation_precision, (
            f"Citation precision {r.citation_precision} for '{r.sample.query}' below {settings.min_citation_precision}"
        )


def test_answer_recall_meets_bar(evaluator):
    results = evaluator.run()
    from config.settings import settings
    for r in results:
        assert r.answer_recall >= settings.min_answer_recall, (
            f"Answer recall {r.answer_recall} for '{r.sample.query}' below {settings.min_answer_recall}"
        )
