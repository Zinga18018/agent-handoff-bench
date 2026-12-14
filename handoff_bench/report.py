"""Generate a standalone HTML explorer from freshly computed benchmark runs."""
import argparse
import json
from pathlib import Path

from .__main__ import DATA, read_json, run

TEMPLATE = Path(__file__).with_name("report_template.html")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", nargs="?", type=Path, default=Path("index.html"))
    args = p.parse_args()
    payload = {split: {cap: run(split, cap) for cap in (0, 1, 2)} for split in ("dev", "test")}
    payload["documents"] = {d["id"]: d for d in read_json(DATA / "corpus.json")}
    safe_data = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    args.output.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__REPORT_DATA__", safe_data), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
