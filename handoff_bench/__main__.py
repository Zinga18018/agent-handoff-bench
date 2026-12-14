"""Run a paired, deterministic evaluation and inspect its handoffs."""
import argparse
import json
from pathlib import Path

from .agents import Document, Retriever, execute
from .evaluator import assess, summarize

DATA = Path(__file__).resolve().parent.parent / "data"
STRATEGIES = ("baseline", "verify", "handoff")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(split, retries=1, case=None):
    gold = read_json(DATA / f"{split}.json")
    if case is not None:
        gold = [row for row in gold if row["id"] == case]
        if not gold:
            raise ValueError(f"{case} is not on the {split} split")
    retriever = Retriever([Document(**item) for item in read_json(DATA / "corpus.json")])
    strategies = {}
    for strategy in STRATEGIES:
        rows = []
        for entry in gold:
            result = execute(entry["question"], retriever, strategy, retries)
            rows.append({"id": entry["id"], "slice": entry["slice"], "question": entry["question"],
                         "gold": {k: entry[k] for k in ("answer", "sources")}, "result": result,
                         "outcome": assess(entry, result)})
        slices = {name: summarize([row for row in rows if row["slice"] == name])
                  for name in sorted({row["slice"] for row in rows})}
        strategies[strategy] = {"summary": summarize(rows), "slices": slices, "cases": rows}
    return {"split": split, "workflow_retry_limit": retries, "strategies": strategies}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--retries", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--case", help="Inspect one case, e.g. T02")
    parser.add_argument("--json", type=Path, metavar="FILE", help="Write predictions, gold, slices and traces")
    args = parser.parse_args()
    try:
        report = run(args.split, args.retries, args.case)
    except ValueError as err:
        parser.error(str(err))
    print(f"{args.split.upper()} · {args.case or 'all cases'} · handoff retry cap {args.retries}")
    print(f"{'strategy':<12} {'n':>3} {'supported':>10} {'unsupported':>11} {'good abstain':>12} {'missed':>6} {'role calls/q':>12}")
    for key, result in report["strategies"].items():
        s = result["summary"]
        print(f"{key:<12} {s['n']:>3} {s['supported']:>10} {s['unsupported']:>11} "
              f"{s['correct_abstain']:>12} {s['missed_answer']:>6} {s['mean_role_calls']:>12.2f}")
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
