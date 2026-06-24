"""
Run evaluation and print pass/fail for CI.
Exit code 0 = gate passed, 1 = gate failed.
"""
import sys
from src.pipeline import load_pipeline_from_disk
from src.evaluation import Evaluator, TEST_SUITE


def main():
    print("=" * 60)
    print("  RAG Evaluation & Regression Gate")
    print("=" * 60)

    crew = load_pipeline_from_disk()
    evaluator = Evaluator(crew)
    results = evaluator.run(samples=TEST_SUITE)
    passed = evaluator.gate_check(results)

    print("=" * 60)
    print(f"  GATE RESULT: {'PASSED' if passed else 'FAILED'}")
    print("=" * 60)

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
