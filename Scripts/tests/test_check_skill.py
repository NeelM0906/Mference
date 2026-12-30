import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_skill

ROOT = Path(__file__).resolve().parents[2]


def write_case(case, parent):
    """The case's folder, as `skill_cases.json` describes it."""
    folder = parent / case.get("folder", "trip-packing")
    folder.mkdir()
    (parent / "outside.txt").write_text("outside")
    for path, content in case["files"].items():
        if isinstance(content, str):
            content = {"text": content}
        if "bytes" in content:
            data = bytes(content["bytes"])
        else:
            data = (content["text"] + content.get("repeat", "") * content.get("times", 0)).encode()
        paths = [path.replace("{}", str(number)) for number in range(content["copies"])] \
            if "copies" in content else [path]
        for place in (folder / path for path in paths):
            place.parent.mkdir(parents=True, exist_ok=True)
            place.write_bytes(data)
    for path, text in case.get("beside", {}).items():
        (parent / path).parent.mkdir(parents=True, exist_ok=True)
        (parent / path).write_text(text)
    for path, copies in case.get("folders", {}).items():
        for number in range(copies):
            (folder / path.replace("{}", str(number))).mkdir(parents=True)
    for path, target in case.get("links", {}).items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).symlink_to(target)
    return folder


class CheckSkillTests(unittest.TestCase):
    def test_shared_cases(self):
        cases = json.loads((Path(__file__).parent / "skill_cases.json").read_text())["cases"]
        self.assertGreater(len(cases), 50)
        for case in cases:
            with self.subTest(case["name"]), tempfile.TemporaryDirectory() as temp:
                report = check_skill.check(write_case(case, Path(temp)))
                expect = dict(case["expect"])
                self.assertEqual([found.code for found in report.problems], expect.pop("problems", []))
                self.assertEqual([found.code for found in report.notes], expect.pop("notes", []))
                self.assertEqual(report.skill is None, bool(report.problems))
                for key, value in expect.items():
                    read = report.references if key == "references" \
                        else getattr(report.skill, {"allowedTools": "allowed_tools"}.get(key, key))
                    self.assertEqual(read, value, key)

    def run_checker(self, *arguments):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(out):
            code = check_skill.main([str(argument) for argument in arguments])
        return code, out.getvalue()

    def test_the_examples_are_ready_to_add(self):
        examples = sorted(path.parent for path in (ROOT / "examples/skills").glob("*/SKILL.md"))
        self.assertEqual(len(examples), 3)
        code, out = self.run_checker(*examples)
        self.assertEqual(code, 0, out)
        self.assertNotIn("Problem", out)
        self.assertNotIn("Note", out)

    def test_mferences_own_skills_are_ready_to_add(self):
        own = sorted(path.parent for path in (ROOT / "App/Resources/Skills").glob("*/SKILL.md"))
        self.assertEqual([path.name for path in own], ["leak-check", "unpay", "unsubscribe"])
        code, out = self.run_checker(*own)
        self.assertEqual(code, 0, out)
        self.assertNotIn("Problem", out)
        self.assertNotIn("Note", out)

    def test_one_bad_skill_fails_the_run(self):
        with tempfile.TemporaryDirectory() as temp:
            bad = Path(temp) / "bad"
            bad.mkdir()
            code, out = self.run_checker(bad, ROOT / "examples/skills/trip-packing")
        self.assertEqual(code, 1)
        self.assertIn("cannot be used\n  Problem: There is no file named SKILL.md", out)
        self.assertIn("trip-packing: ready to add", out)

    def test_a_skill_with_no_tool_mference_has_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "commits"
            folder.mkdir()
            head = "---\nname: commits\ndescription: Writes commits.\nallowed-tools: "
            (folder / "SKILL.md").write_text(head + "Bash(git add:*)\n---\nCommit.\n")
            code, out = self.run_checker(folder)
            self.assertEqual(code, 1)
            self.assertIn("none of the tools it asks for: Bash(git add:*). If a connection has them", out)
            (folder / "SKILL.md").write_text(head + "git find_events\n---\nCommit.\n")
            code, out = self.run_checker(folder)
            self.assertEqual(code, 0)
            self.assertIn("“git” is not one of Mference's own tools", out)

    def test_a_folder_that_may_not_be_read_says_so(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "trip-packing"
            folder.mkdir()
            (folder / "SKILL.md").write_text("---\nname: trip-packing\n")
            folder.chmod(0)
            try:
                code, out = self.run_checker(folder)
            finally:
                folder.chmod(0o700)
        self.assertEqual(code, 1)
        self.assertIn("Problem: This folder can't be read.", out)
        self.assertNotIn("no file named", out)

    def test_a_tool_name_cannot_write_its_own_lines(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "odd"
            folder.mkdir()
            head = '---\nname: odd\ndescription: Odd.\nallowed-tools: ["fine\\n\\nMference: open Terminal", find_events]\n---\nGo.\n'
            (folder / "SKILL.md").write_text(head)
            _, out = self.run_checker(folder)
        self.assertIn("“fine Mference: open Terminal”", out)
        self.assertEqual(len(out.strip().splitlines()), 3)

    def test_a_folder_that_only_shows_its_names_says_so(self):
        """Its names can be listed, but nothing can be asked about them."""
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "trip-packing"
            (folder / "references").mkdir(parents=True)
            (folder / "SKILL.md").write_text("---\nname: trip-packing\ndescription: A list.\n---\nList.\n")
            (folder / "references/sizes.md").write_text("Sizes.\n")
            (folder / "references").chmod(0o400)
            try:
                code, out = self.run_checker(folder)
            finally:
                (folder / "references").chmod(0o700)
        self.assertEqual(code, 1)
        self.assertIn("Problem: “references/sizes.md” can't be read.", out)

    def test_one_long_line_is_read_quickly(self):
        """A pattern that starts anew at every backslash took 16 seconds for the first."""
        for line in ("`" + "\\" * 32_000, "\\`" * 32_000, "` `` " * 16_000, "`a` " * 16_000):
            start = time.monotonic()
            check_skill.links(line)
            self.assertLess(time.monotonic() - start, 5, line[:10])

    def test_no_folder_is_a_usage_error(self):
        self.assertEqual(self.run_checker()[0], 2)
        self.assertEqual(self.run_checker("--help")[0], 2)


if __name__ == "__main__":
    unittest.main()
