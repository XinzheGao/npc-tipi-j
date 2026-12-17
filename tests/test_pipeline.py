import csv
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from npc_eval.__main__ import public_summary
from npc_eval.client import DeepSeek
from npc_eval.core import (ROLES, SCENES, TURNS, check_dialogue, measurement,
                           question, scenario, score, verdict)
from npc_eval.pipeline import cached, demo, judgments, summarize

BASE = Path(__file__).resolve().parents[1]


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_factor_order_and_direction(self):
        self.assertEqual(score([4] * 10), [0.5] * 5)
        high = [7, 1, 7, 7, 7, 1, 7, 1, 1, 1]
        self.assertEqual(score(high), [1] * 5)
        self.assertEqual(score([8 - i for i in high]), [0] * 5)
        for idx, (pos, neg) in enumerate([(1, 6), (7, 2), (3, 8), (4, 9), (5, 10)]):
            row = [4] * 10
            row[pos - 1], row[neg - 1] = 7, 1
            expected = [0.5] * 5
            expected[idx] = 1
            self.assertEqual(score(row), expected)

    def test_reject_invalid_answers(self):
        for value in ([4] * 9, [True] * 10, [8] * 10, [0] * 10, [3.0] * 10):
            with self.assertRaises(ValueError):
                score(value)

    def test_normalization_and_no_cancellation(self):
        self.assertAlmostEqual(scenario("love")[1]["Aki"][0], 5.5 / 6)
        self.assertEqual(scenario("quake")[1]["Rina"][1], 0.17)
        self.assertAlmostEqual(measurement([4] * 10, [0, 1, .5, .5, .5])[-1], .2)

    def test_dialogue_and_history(self):
        turns = [{role: f"turn={t}." for role in ROLES} for t in TURNS]
        check_dialogue(turns)
        text = question(turns, 3, "Mika", "test form")
        self.assertIn("turn=3.", text)
        self.assertNotIn("turn=4.", text)
        self.assertNotIn("0.83", text)
        with self.assertRaises(ValueError):
            check_dialogue(turns[:-1])
        del turns[0]["Aki"]
        with self.assertRaises(ValueError):
            check_dialogue(turns)

    def test_review_rules(self):
        self.assertEqual(verdict("love", "1", "", ""), 1)
        self.assertEqual(verdict("quake", "", "0" * 7 + "1" * 8, "0"), 1)
        self.assertEqual(verdict("quake", "", "0" * 8 + "1" * 7, "0"), 0)
        self.assertEqual(verdict("quake", "", "0" + "1" * 14, "1"), 0)
        with self.assertRaises(ValueError):
            verdict("quake", "", "1" * 15, "1")

    def test_cache_resumes_and_detects_changes(self):
        path = self.root / "cache.json"
        cached(path, "one", 256, score, lambda *_: [4] * 10, "live")
        self.assertEqual(cached(path, "one", 256, score, None, "live"), [4] * 10)
        with self.assertRaises(ValueError):
            cached(path, "different", 256, score, None, "live")
        path.write_text(path.read_text().replace("4,", "3,", 1))
        with self.assertRaises(ValueError):
            cached(path, "one", 256, score, None, "live")

    def test_incomplete_or_invalid_not_scored(self):
        path = self.root / "bad.json"
        with self.assertRaises(ValueError):
            cached(path, "q", 256, score, lambda *_: [0] * 10, "live")
        self.assertFalse(path.exists())
        with self.assertRaises(ValueError):
            summarize(self.root, {}, {})

    @patch("npc_eval.client.http.client.HTTPSConnection", side_effect=AssertionError)
    def test_demo_offline_and_missing_group(self, _):
        report = demo(self.root)
        self.assertIn("Synthetic demo", report)
        self.assertEqual(demo(self.root), report)
        for name, count in {"rounds": 150, "pairs": 10, "groups": 4,
                            "factors": 10, "trend": 30, "summary": 2}.items():
            with (self.root / "results" / f"{name}.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), count)
            if name == "groups":
                self.assertEqual([r["mean_MAE"] for r in rows if r["n"] == "0"], ["NA"])
        with self.assertRaises(ValueError):
            judgments(self.root / "review.csv")

    @patch("npc_eval.client.http.client.HTTPSConnection")
    def test_credentials_and_response_metadata_not_cached(self, connection):
        token = os.urandom(22).hex()
        reply = connection.return_value.getresponse.return_value
        reply.status = 200
        reply.read.return_value = json.dumps({"id": "provider-id", "model": "deepseek-test",
            "choices": [{"finish_reason": "stop",
                         "message": {"content": json.dumps([3] * 10)}}]}).encode()
        path = self.root / "result.json"
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": token}):
            cached(path, "private input", 256, score, DeepSeek(), "live")
        for secret in (token, "private input", "provider-id"):
            self.assertNotIn(secret, path.read_text())
        self.assertNotIn(token, connection.return_value.request.call_args.args[2].decode())

    @patch("npc_eval.client.http.client.HTTPSConnection")
    def test_no_redirect_or_error_body(self, connection):
        response = connection.return_value.getresponse.return_value
        response.status = 302
        with patch("npc_eval.client.read_key", return_value=os.urandom(22).hex()):
            with self.assertRaisesRegex(RuntimeError, "HTTP 302"):
                DeepSeek()("test", 256)
        response.read.assert_not_called()
        connection.return_value.request.assert_called_once()

    def test_published_aggregates(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            public_summary(BASE / "results/turn_means.csv")
        for s, value in zip(SCENES, ("0.0897", "0.2097")):
            self.assertIn(value, next(line for line in buf.getvalue().splitlines()
                                      if line.startswith(s)))


if __name__ == "__main__":
    unittest.main()
