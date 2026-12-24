"""Tests for the app-prompt guard in Scripts/parity/inkling2/make_acceptance_corpus.py.

The frozen agent-acceptance-v1 corpus reproduces the app's chat prompts at a
commit from web-answers.v2 and the Find prompt alone. A commit where the app
sends something else must be refused, not turned into a corpus that scores a
prompt the app never sends. No model, no network.
"""
import importlib.util
import os
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "make_acceptance_corpus", ROOT / "Scripts" / "parity" / "inkling2" / "make_acceptance_corpus.py")
corpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(corpus)


class AppPromptGuardTests(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        os.chdir(ROOT)

    def tearDown(self):
        os.chdir(self._cwd)

    def test_refuses_a_commit_that_sends_the_shared_chat_prompt(self):
        # HEAD has ChatSystemPrompt (a base prompt before every chat's tool
        # prompt) and web-answers v3, which this corpus does not reproduce.
        # In a source tarball the only available revision is the extracted tree.
        # Keep the real commit lookup in a checkout, including linked worktrees.
        def archived_file(commit, path):
            self.assertEqual(commit, "HEAD")
            return (ROOT / path).is_file()

        lookup = nullcontext() if (ROOT / ".git").exists() else patch.object(corpus, "git_has", archived_file)
        with lookup, self.assertRaises(SystemExit) as raised:
            corpus.app_tools("HEAD")
        self.assertIn("update make_acceptance_corpus.py", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
