"""Exercise argument routing without running Swift or touching a project."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class TestRunnerTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[2]

    def invoke(self, *args):
        with tempfile.TemporaryDirectory() as temp:
            fake = Path(temp) / "swift"
            fake.write_text('#!/bin/bash\nprintf "%s\\0" "$PWD" "$@"\n')
            fake.chmod(0o755)
            env = dict(os.environ, PATH=temp + os.pathsep + os.environ["PATH"], DEVELOPER_DIR=temp)
            out = subprocess.check_output([self.root / "Scripts/test.sh", *args], cwd=temp, env=env)
            return out.decode().rstrip("\0").split("\0")

    def test_explicit_package_reaches_swift_even_when_first(self):
        for package in ("App", "App/Scripts/OfflineInstaller", "Other package"):
            with self.subTest(package=package):
                flags = ["--package-path", package, "--filter", "OnlyThisSuite"]
                self.assertEqual(self.invoke(*flags), [str(self.root), "test", "--no-parallel", *flags])

    def test_default_and_explicit_root_still_run_from_the_repo_root(self):
        for flags in ([], ["--package-path", str(self.root)]):
            self.assertEqual(self.invoke(*flags, "--skip-build"),
                             [str(self.root), "test", "--no-parallel", "--skip-build"])

    def test_malformed_option_is_left_for_swift_to_reject(self):
        self.assertEqual(self.invoke("--package-path")[-1], "--package-path")


if __name__ == "__main__":
    unittest.main()
