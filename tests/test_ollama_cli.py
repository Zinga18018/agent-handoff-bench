"""Exercise the public CLI against a fake local HTTP transport, not an LLM."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def endpoint(respond):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            status, data = respond(body)
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if status == 302:
                self.send_header("Location", "https://example.invalid/")
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        thread.start()
        try:
            yield server.server_port, requests
        finally:
            server.shutdown()
            thread.join()


def success(model, content):
    return 200, {"model": model, "message": {"role": "assistant", "content": json.dumps(content)},
                 "done": True, "done_reason": "stop", "prompt_eval_count": 100, "eval_count": 12}


def responder(body):
    payload = json.loads(body["messages"][1]["content"])
    source = payload["evidence"]
    if "draft" in payload:
        return success(body["model"], {"accept": source["tier"] == "approved", "reason": source["tier"]})
    # Scripted outputs for T02; deliberately not a real model result.
    answer = {"nova-archive": "Europe", "nova-live": "Canada"}[source["id"]]
    return success(body["model"], {"answer": answer, "citations": [source["id"]]})


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "handoff_bench", *args],
                          cwd=ROOT, env={**os.environ, "HTTP_PROXY": "http://127.0.0.1:1"},
                          text=True, capture_output=True, timeout=12)


class OllamaCLITest(unittest.TestCase):
    def test_paired_inference_retry_usage_and_gold_isolation(self):
        with TemporaryDirectory() as folder, endpoint(responder) as (port, calls):
            path = Path(folder) / "result.json"
            result = run_cli("--case", "T02", "--writer-model", "writer:small",
                             "--verifier-model", "judge:small", "--ollama-port", str(port), "--json", str(path))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Local Ollama", result.stdout)
            report = json.loads(path.read_text())
            self.assertEqual(report["execution"]["models"], {"writer": "writer:small", "verifier": "judge:small"})
            self.assertEqual(report["execution"]["case_ids"], ["T02"])
            self.assertEqual(len(calls), 7)
            for route, body in calls:
                self.assertEqual(route, "/api/chat")
                self.assertIs(body["stream"], False)
                self.assertNotIn("tools", body)
                self.assertEqual(body["options"]["num_predict"], 256)
                self.assertIn("properties", body["format"])
                payload = json.loads(body["messages"][1]["content"])
                self.assertEqual(set(payload["evidence"]), {"id", "title", "tier", "text"})
                self.assertEqual(set(payload), {"question", "evidence", "draft"} if body["model"] == "judge:small"
                                 else {"question", "evidence"})
            row, = report["strategies"]["handoff"]["cases"]
            self.assertEqual(row["outcome"], "supported")
            self.assertEqual([x["event"] for x in row["result"]["trace"]],
                             ["ranked", "draft", "retry", "draft", "accept"])
            self.assertTrue(all(x["wall_ms"] >= 0 for x in row["result"]["trace"][1:]))
            self.assertEqual(row["result"]["trace"][-1]["output_tokens"], 12)
            self.assertEqual(report["strategies"]["handoff"]["model_usage"]["requests"], 4)

    def test_malformed_and_redirect_fail_without_writing_output(self):
        cases = [
            (lambda _: (200, {"done": True, "message": {"content": "oops"}}), "invalid Ollama response"),
            (lambda _: (302, {}), "HTTP 302"),
            (lambda body: success(body["model"], {"answer": "wrong", "citations": ["outside"]}), "does not match role schema"),
        ]
        for reply, expected in cases:
            with self.subTest(expected=expected), TemporaryDirectory() as folder, endpoint(reply) as (port, calls):
                path = Path(folder) / "result.json"
                result = run_cli("--case", "T02", "--writer-model", "writer", "--ollama-port", str(port), "--json", str(path))
                self.assertEqual(result.returncode, 1)
                self.assertIn(expected, result.stderr)
                self.assertIn("T02 / baseline", result.stderr)
                self.assertFalse(path.exists())
                self.assertEqual(len(calls), 1)

    def test_hard_cap_and_null_answer_skip_verifier(self):
        def abstain(body):
            return success(body["model"], {"answer": None, "citations": []})

        with endpoint(abstain) as (port, calls), TemporaryDirectory() as folder:
            path = Path(folder) / "result.json"
            result = run_cli("--writer-model", "small", "--ollama-port", str(port), "--json", str(path))
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(path.read_text())
            self.assertEqual(report["execution"]["case_ids"], ["T01", "T02", "T03", "T04"])
            self.assertNotIn("draft", [key for _, b in calls for key in json.loads(b["messages"][1]["content"])])
            self.assertLessEqual(len(calls), 4 * 9)
            result = run_cli("--writer-model", "small", "--max-cases", "5")
            self.assertEqual(result.returncode, 2)
            self.assertIn("invalid choice", result.stderr)

    def test_cli_rejects_cloud_tag_and_endpoint_flags_without_opt_in(self):
        result = run_cli("--writer-model", "sample:cloud")
        self.assertEqual(result.returncode, 2)
        self.assertIn("cloud model tags", result.stderr)
        result = run_cli("--ollama-port", "8090")
        self.assertEqual(result.returncode, 2)
        self.assertIn("require --writer-model", result.stderr)


if __name__ == "__main__":
    unittest.main()
