import argparse
import sys
from config.settings import settings
from src.monitoring import get_collector


def main():
    parser = argparse.ArgumentParser(description="Ask My Docs - Production RAG System")
    parser.add_argument("--query", "-q", type=str, help="Single query to answer")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive chat mode")
    parser.add_argument("--build", "-b", action="store_true", help="Build index and exit")
    parser.add_argument("--eval", "-e", action="store_true", help="Run evaluation suite")
    parser.add_argument("--gate", "-g", action="store_true", help="Run CI regression gate")
    args = parser.parse_args()

    if args.build:
        from src.pipeline import build_pipeline
        build_pipeline()
        print("[main] Index built successfully.")
        return

    from src.pipeline import load_pipeline_from_disk
    from src.evaluation import Evaluator, TEST_SUITE

    crew = load_pipeline_from_disk()

    if args.eval:
        evaluator = Evaluator(crew)
        results = evaluator.run()
        if args.gate:
            passed = evaluator.gate_check(results)
            sys.exit(0 if passed else 1)
        return

    if args.gate:
        evaluator = Evaluator(crew)
        results = evaluator.run(samples=TEST_SUITE)
        passed = evaluator.gate_check(results)
        sys.exit(0 if passed else 1)
        return

    if args.query:
        result = crew.ask(args.query)
        print(f"\nAnswer: {result['answer']}\n")
        print(f"Citations: {len(result['citations'])}")
        print(f"Latency: {result['latency_ms']}ms | Cost: ${result['cost']}")
        print(f"Trace: {result['trace_id']}")
        return

    if args.interactive:
        print("Ask My Docs - Interactive Mode (type 'exit' to quit)")
        print(f"Data: {settings.data_path}\n")
        while True:
            try:
                q = input("> ").strip()
                if q.lower() in ("exit", "quit"):
                    break
                if not q:
                    continue
                result = crew.ask(q)
                print(f"\n{result['answer']}\n")
                print(f"[latency={result['latency_ms']}ms cost=${result['cost']}]\n")
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
