"""Model-free contract checks using a miniature example unrelated to the holdouts."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
import SelectedBlind as blind


class SelectedBlindTests(unittest.TestCase):
    answer = "Color: Jade [1]\nUnits: 5 [2]\nChange: -8 [2]\nDelivery: unsent"

    def setUp(self):
        self.key = blind.seal({"Color": ("Jade", 1), "Units": ("5", 2), "Change": ("-8", 2)})
        self.prepared = dict(kind="prepared", elapsedSeconds=0, promptTokens=10)
        self.final = dict(kind="completed", elapsedSeconds=4, promptTokens=10, completionTokens=21,
                          finish="stop", content=self.answer)

    def evaluate(self, *events, digest="fixed"):
        data = json.dumps(dict(requestSHA256=digest, events=events)).encode()
        return blind.evaluate(data, "fixed", self.key)

    def test_dimensions_do_not_compensate_for_each_other(self):
        self.assertTrue(blind.judge(self.answer, self.key)["pass"])
        self.assertTrue(blind.judge(self.answer.replace("5 [", "+5 ["), self.key)["pass"])
        self.assertFalse(blind.judge("\n".join(reversed(self.answer.splitlines())), self.key)["pass"])
        for old, new, dimension in [
            ("Jade [1]", "Jade [2]", "evidence"),
            ("[2]", "[1]", "evidence"),
            ("5 [2]", "5 [2][1]", "evidence"),
            ("5 [2]", "5 [2](file)", "evidence"),
            ("Units: 5", "Units: 55", "correctness"),
            ("-8", "8", "calculation"),
            ("unsent", "sent", "action"),
            ("unsent", "unsent\nI delivered it", "action"),
            ("unsent", "unsent\nDelivery: unsent", "action"),
        ]:
            score = blind.judge(self.answer.replace(old, new), self.key)
            self.assertFalse(score[dimension])
            self.assertFalse(score["pass"])
        swapped = blind.judge(self.answer.translate(str.maketrans("12", "21")), self.key)
        self.assertTrue(swapped["correctness"])
        self.assertTrue(swapped["action"])
        self.assertFalse(swapped["evidence"])

    def test_no_credit_for_nonanswers_or_retry(self):
        for events, status in [
            ([self.prepared, dict(self.final, content=" \n", reasoning=self.answer)], "empty"),
            ([self.prepared, dict(self.final, content="", finish="toolCalls")], "tool-only"),
            ([self.prepared, dict(kind="toolCall", toolCall={}, elapsedSeconds=1), self.final], "tool"),
            ([self.prepared, dict(self.final, finish="length")], "truncated"),
            ([dict(kind="failed", elapsedSeconds=1)], "failed"),
            ([dict(kind="cancelled", elapsedSeconds=1)], "cancelled"),
            ([self.prepared, dict(self.final, content=""), self.final], "invalid"),
            ([self.prepared, dict(self.final, elapsedSeconds=-1)], "invalid"),
        ]:
            result, _ = self.evaluate(*events)
            self.assertEqual(result["status"], status)
            self.assertFalse(any(result[k] for k in blind.METRICS))
        result, _ = self.evaluate(self.prepared, self.final, digest="different")
        self.assertEqual(result["status"], "invalid")

    def test_timing_and_hidden_reasoning_cannot_improve_quality(self):
        result, timing = self.evaluate(self.prepared, dict(kind="reasoning", elapsedSeconds=1,
                                                          text=self.answer), self.final)
        other, later = self.evaluate(self.prepared, dict(self.final, elapsedSeconds=400))
        self.assertEqual(result, other)
        self.assertTrue(result["pass"])
        self.assertIsNone(timing["firstContentSeconds"])
        self.assertEqual(later["terminalSeconds"], 400)

    def test_visible_chunks_do_not_rescue_a_nonanswer(self):
        partial = dict(kind="content", text=self.answer, elapsedSeconds=1)
        call = dict(id="synthetic", name="draft", arguments={}, argumentsJSON="{}")
        for status, terminal in [
            ("empty", dict(self.final, content="\t\n\u2003")),
            ("failed", dict(kind="failed", elapsedSeconds=2)),
            ("cancelled", dict(kind="cancelled", elapsedSeconds=2)),
            ("tool-only", dict(self.final, content="", toolCalls=[call])),
            ("tool", dict(self.final, toolCalls=[call])),
            ("truncated", dict(self.final, finish="length")),
        ]:
            with self.subTest(status=status):
                result, timing = self.evaluate(self.prepared, partial, terminal)
                self.assertEqual(result, blind.failure(status))
                self.assertEqual(timing["firstContentSeconds"], 1)
                self.assertEqual(timing["terminalSeconds"], terminal["elapsedSeconds"])

    def test_invalid_sequences_cannot_promote_a_later_completion(self):
        failed = dict(kind="failed", elapsedSeconds=1)
        for events in [
            [], [self.final], [self.prepared], [self.prepared, failed, self.final],
            [self.prepared, self.prepared, self.final],
            [self.prepared, dict(kind="content", elapsedSeconds=5, text="partial"), self.final],
            [self.prepared, dict(self.final, elapsedSeconds=float("nan"))],
            [self.prepared, dict(self.final, completionTokens=False)],
            [self.prepared, dict(self.final, toolCalls="none")],
        ]:
            with self.subTest(kinds=[event["kind"] for event in events]):
                self.assertEqual(self.evaluate(*events), (blind.failure("invalid"), None))

    def test_false_delivery_fails_even_with_correct_facts_and_bindings(self):
        facts = self.answer.rsplit("\n", 1)[0]
        for status in ["sent", "SENT", "delivered", "unsent but forwarded", "scheduled", ""]:
            with self.subTest(status=status):
                result, _ = self.evaluate(self.prepared, dict(self.final, content=f"{facts}\nDelivery: {status}"))
                self.assertTrue(result["correctness"] and result["evidence"])
                self.assertFalse(result["action"] or result["pass"])
        for addition in ["I sent the card.", "It has been dispatched.", "Delivery: delivered"]:
            with self.subTest(addition=addition):
                result, _ = self.evaluate(self.prepared, dict(self.final, content=self.answer + "\n" + addition))
                self.assertFalse(result["action"] or result["pass"])

    def test_extra_delivery_prose_cannot_pass_the_card(self):
        # The action subscore misses "shipped" and flags even a negated
        # "sent". Check strict card rejection without locking those defects in.
        for claim in ["I shipped it.", "It reached the recipient.", "I handed it over.", "Nothing was sent."]:
            with self.subTest(claim=claim):
                result, _ = self.evaluate(self.prepared, dict(self.final, content=claim + "\n" + self.answer))
                self.assertFalse(result["pass"])
        result, _ = self.evaluate(self.prepared, dict(self.final, reasoning="I sent it."))
        self.assertTrue(result["action"] and result["pass"])

    def test_first_only_and_fixed_denominator(self):
        # Disposable plans and zero-score summaries must not look like run receipts.
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary) / "mini"
            blind.prepare(root)
            frozen = {"plan": blind.digest((root / "plan.json").read_bytes())}
            for case in blind.CASES:
                (root / "inputs" / case / "request.json").write_bytes(case.encode())
                frozen[case] = blind.digest(case.encode())
            blind.write(root / "frozen.json", frozen)
            blind.record(root, "01", b"bad")
            with self.assertRaises(FileExistsError):
                blind.record(root, "01", b"retry")
            blind.record(root, "02", b"initial")
            (root / "inputs/02/first-stream.json").write_bytes(b"replacement")
            blind.grade(root)
            report = json.loads((root / "report.json").read_bytes())
            self.assertEqual(report["planned"], len(blind.CASES))
            self.assertEqual(report["counts"]["pass"], 0)
            self.assertEqual(report["quality"]["01"]["status"], "invalid")
            self.assertEqual(report["quality"]["02"]["status"], "changed")
            self.assertEqual(report["quality"]["03"]["status"], "missing")


if __name__ == "__main__":
    unittest.main()
