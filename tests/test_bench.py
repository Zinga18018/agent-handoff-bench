import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from handoff_bench.__main__ import DATA, read_json, run
from handoff_bench.agents import Document, Retriever, execute
from handoff_bench.evaluator import assess


class BenchTests(unittest.TestCase):
    def case(self, case, retries=1):
        return run("test", retries, case)["strategies"]

    def test_replay_is_deterministic(self):
        self.assertEqual(run("test"), run("test"))

    def test_one_retry_recovers_correct_source(self):
        output = self.case("T02")
        self.assertEqual(output["baseline"]["cases"][0]["outcome"], "unsupported")
        self.assertEqual(output["verify"]["cases"][0]["outcome"], "missed_answer")
        handoff = output["handoff"]["cases"][0]
        self.assertEqual(handoff["outcome"], "supported")
        self.assertEqual(handoff["result"]["citations"], ["nova-live"])
        self.assertEqual([i["event"] for i in handoff["result"]["trace"]],
                         ["ranked", "draft", "retry", "draft", "accept"])

    def test_verifier_accept_is_not_a_gold_pass(self):
        row = self.case("T08")["handoff"]["cases"][0]
        self.assertEqual(row["result"]["trace"][-1]["event"], "accept")
        self.assertEqual(row["result"]["answer"], "60 days")
        self.assertEqual(row["outcome"], "unsupported")

    def test_cap_changes_outcome_and_work(self):
        one = self.case("T09", 1)["handoff"]["cases"][0]
        self.assertEqual(one["outcome"], "missed_answer")
        self.assertEqual(one["result"]["role_calls"], 5)
        two = self.case("T09", 2)["handoff"]["cases"][0]
        self.assertEqual(two["outcome"], "supported")
        self.assertEqual(two["result"]["role_calls"], 7)

    def test_unknown_can_be_correct_abstain(self):
        row = self.case("T06")["handoff"]["cases"][0]
        self.assertEqual(row["outcome"], "correct_abstain")
        self.assertEqual(row["result"]["citations"], [])

    def test_correct_text_wrong_or_extra_reference_fails(self):
        gold = {"answer": "Canada", "sources": ["nova-live"]}
        for sources in ([], ["nova-archive"], ["nova-live", "nova-archive"]):
            self.assertEqual(assess(gold, {"answer":"Canada","citations":sources}), "unsupported")
        self.assertEqual(assess(gold, {"answer":" CANADA ","citations":["nova-live"]}), "supported")

    def test_fixtures_have_disjoint_question_ids_and_valid_sources(self):
        corpus = {d["id"] for d in read_json(DATA / "corpus.json")}
        dev, test = [read_json(DATA / f"{name}.json") for name in ("dev", "test")]
        ids = [x["id"] for x in dev + test]
        self.assertEqual(len(ids), len(set(ids)))
        for row in dev + test:
            self.assertTrue(set(row["sources"]) <= corpus)
            self.assertEqual(bool(row["sources"]), row["answer"] is not None)

    def test_role_call_cap_including_empty_retrieval(self):
        report = run("test", 1)
        for row in report["strategies"]["handoff"]["cases"]:
            result = row["result"]
            self.assertLessEqual(result["role_calls"], 5)
            self.assertEqual(result["role_calls"], len(result["trace"]))
        empty = execute("zzzzzz", Retriever([]), "handoff")
        self.assertIsNone(empty["answer"])
        self.assertEqual(empty["role_calls"], 1)

    def test_cli_creates_auditable_json(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "test.json"
            cli = subprocess.run([sys.executable, "-m", "handoff_bench", "--case", "T08", "--json", str(dest)],
                                 check=True, capture_output=True, text=True)
            self.assertIn("unsupported", cli.stdout)
            self.assertEqual(json.loads(dest.read_text()), self.case_report())

    @staticmethod
    def case_report():
        return run("test", 1, "T08")


if __name__ == "__main__":
    unittest.main()
