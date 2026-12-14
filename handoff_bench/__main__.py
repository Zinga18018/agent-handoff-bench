"""Compare three handoff strategies with deterministic or local model roles."""
import argparse
import json
from pathlib import Path

from .agents import Document, Retriever, execute
from .evaluator import assess, summarize
from .ollama import MAX_CASES, ModelError, OllamaRoles

DATA = Path(__file__).resolve().parent.parent / "data"
STRATEGIES = ("baseline", "verify", "handoff")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(split, retries=1, case=None, *, roles=None, max_cases=None):
    gold = read_json(DATA / f"{split}.json")
    if case is not None:
        gold = [row for row in gold if row["id"] == case]
        if not gold:
            raise ValueError(f"{case} is not on the {split} split")
    if roles is not None:
        limit = MAX_CASES if max_cases is None else max_cases
        if type(limit) is not int or not 1 <= limit <= MAX_CASES:
            raise ValueError(f"model runs support 1–{MAX_CASES} cases")
        gold = gold[:limit]
    elif max_cases is not None:
        raise ValueError("a case limit is only supported in model mode")
    retriever = Retriever([Document(**item) for item in read_json(DATA / "corpus.json")])
    strategies = {}
    for strategy in STRATEGIES:
        rows = []
        for entry in gold:
            try:
                result = execute(entry["question"], retriever, strategy, retries, roles=roles)
            except ModelError as error:
                raise ModelError(f"{entry['id']} / {strategy}: {error}") from error
            rows.append({"id": entry["id"], "slice": entry["slice"], "question": entry["question"],
                         "gold": {k: entry[k] for k in ("answer", "sources")}, "result": result,
                         "outcome": assess(entry, result)})
        slices = {name: summarize([row for row in rows if row["slice"] == name])
                  for name in sorted({row["slice"] for row in rows})}
        strategies[strategy] = {"summary": summarize(rows), "slices": slices, "cases": rows}
    report = {"split": split, "workflow_retry_limit": retries, "strategies": strategies}
    if roles is not None:
        report["execution"] = roles.describe()
        report["execution"]["case_ids"] = [row["id"] for row in gold]
        for strategy in strategies.values():
            calls = [step for row in strategy["cases"] for step in row["result"]["trace"]
                     if step.get("backend") == "ollama"]
            strategy["model_usage"] = {
                "requests": len(calls),
                "sum_request_wall_ms": round(sum(step["wall_ms"] for step in calls), 1),
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--retries", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--case", help="Inspect one case, e.g. T02")
    parser.add_argument("--json", type=Path, metavar="FILE", help="Write predictions, gold, slices and traces")
    parser.add_argument("--writer-model", metavar="TAG", help="Use local Ollama with an installed writer model")
    parser.add_argument("--verifier-model", metavar="TAG", help="Installed verifier tag; defaults to writer tag")
    parser.add_argument("--ollama-port", type=int, help="Local Ollama port (default: 11434)")
    parser.add_argument("--max-cases", type=int, choices=range(1, MAX_CASES + 1),
                        help=f"Maximum cases in model mode (default and hard cap: {MAX_CASES})")
    args = parser.parse_args()
    try:
        roles = None
        if args.writer_model is not None:
            roles = OllamaRoles(args.writer_model, args.verifier_model,
                                11434 if args.ollama_port is None else args.ollama_port)
        elif any(value is not None for value in (args.verifier_model, args.ollama_port, args.max_cases)):
            raise ValueError("--verifier-model, --ollama-port and --max-cases require --writer-model")
        report = run(args.split, args.retries, args.case, roles=roles, max_cases=args.max_cases)
    except ValueError as err:
        parser.error(str(err))
    except ModelError as err:
        parser.exit(1, f"Model run failed (no report written): {err}\n")
    cases = ", ".join(report["execution"]["case_ids"]) if roles else (args.case or "all cases")
    print(f"{args.split.upper()} · {cases} · handoff retry cap {args.retries}")
    if roles:
        print(f"Local Ollama · writer={roles.models['writer']} · verifier={roles.models['verifier']} · lexical retrieval")
    print(f"{'strategy':<12} {'n':>3} {'supported':>10} {'unsupported':>11} {'good abstain':>12} {'missed':>6} {'role calls/q':>12}")
    for key, result in report["strategies"].items():
        s = result["summary"]
        print(f"{key:<12} {s['n']:>3} {s['supported']:>10} {s['unsupported']:>11} "
              f"{s['correct_abstain']:>12} {s['missed_answer']:>6} {s['mean_role_calls']:>12.2f}")
        if roles:
            usage = result["model_usage"]
            print(f"  model requests={usage['requests']} · request time sum={usage['sum_request_wall_ms']:.1f} ms")
        if args.case:
            row, = result["cases"]
            print(f"  {row['question']}")
            print(f"  result={row['result']['answer']!r} {row['result']['citations']} | gold={row['gold']} | {row['outcome']}")
            for step in row["result"]["trace"]:
                print("  " + json.dumps(step, ensure_ascii=False))
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Traces: {args.json}")


if __name__ == "__main__":
    main()
