"""Only tiny generated Python trees. No cache, network or real runtime required."""
import base64
import csv
import hashlib
import importlib.util
import marshal
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import types
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "searxng"
HELPER = SCRIPTS / "stage_python.py"


class SearxngPrivacyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="private checkout ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / ".runtime-build.fixture"
        minor = f"python{sys.version_info.major}.{sys.version_info.minor}"
        self.stdlib = self.root / "python" / "lib" / minor
        self.site = self.stdlib / "site-packages"
        self.dist = self.site / "demo-1.dist-info"
        self.dist.mkdir(parents=True)

    def stage(self):
        result = subprocess.run([sys.executable, "-I", "-B", str(HELPER), str(self.stdlib)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_wheel_records_keep_package_files_and_licenses(self):
        rows = [["demo/bin/run", "sha256=abc", "3"],
                ["demo/data,1.txt", "", ""],
                ["demo-1.dist-info/licenses/LICENSE", "sha256=def", "5"],
                ["demo-1.dist-info/RECORD", "", ""]]
        dropped = [["demo-1.dist-info/direct_url.json", "", ""],
                   ["../../../bin/run", "", ""], ["../../bin/serve", "", ""], ["bin/tool", "", ""]]
        for name, _, _ in rows[:-1] + [dropped[0]]:
            target = self.site / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("keep" if name != dropped[0][0] else self.root.as_uri())
        (self.site / "bin").mkdir()
        for name in ("run", "serve", "tool"):
            (self.site / "bin" / name).write_text(f"#!{self.root}/python/bin/python3\n")
        record = self.dist / "RECORD"
        with record.open("w", newline="") as stream:
            csv.writer(stream).writerows(rows + dropped)
        self.stage()
        self.assertFalse((self.site / "bin").exists())
        self.assertFalse((self.dist / "direct_url.json").exists())
        with record.open(newline="") as stream:
            self.assertEqual(list(csv.reader(stream)), rows)
        for name, _, _ in rows[:-1]:
            self.assertEqual((self.site / name).read_text(), "keep")

    def test_existing_bytecode_is_replaced_with_relocatable_filenames(self):
        package = self.site / "demo"
        package.mkdir()
        files = [self.stdlib / "fixture.py", package / "__init__.py"]
        for source in files:
            source.write_text("def answer():\n    return 42\n")
            for level in (0, 1):
                stale = Path(py_compile.compile(str(source), optimize=level, doraise=True))
                self.assertIn(str(self.root).encode(), stale.read_bytes())
        self.stage()
        for source in files:
            data = Path(importlib.util.cache_from_source(str(source), optimization="")).read_bytes()
            logical = "SearXNG/runtime/" + source.relative_to(self.root).as_posix()
            code = marshal.loads(data[16:])
            self.assertEqual(code.co_filename, logical)
            nested = next(c for c in code.co_consts if isinstance(c, types.CodeType))
            self.assertEqual(nested.co_filename, logical)
        for path in self.root.rglob("*.pyc"):
            self.assertNotIn(str(self.root).encode(), path.read_bytes())
        moved = self.root.with_name("Relocated")
        self.root.rename(moved)
        probe = "import sys; sys.path.insert(0, sys.argv[1]); import demo; print(demo.answer())"
        result = subprocess.run([sys.executable, "-I", "-B", "-c", probe,
                                 str(moved / self.site.relative_to(self.root))],
                                check=True, capture_output=True, text=True)
        self.assertEqual(result.stdout.strip(), "42")

    def test_never_prunes_a_finished_runtime(self):
        marker = self.dist / "direct_url.json"
        marker.write_text("sentinel")
        moved = self.root.with_name("runtime")
        self.root.rename(moved)
        result = subprocess.run([sys.executable, "-I", "-B", str(HELPER),
                                 str(moved / self.stdlib.relative_to(self.root))],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Expected a temporary SearXNG Python tree", result.stderr)
        self.assertEqual((moved / marker.relative_to(self.root)).read_text(), "sentinel")

    def test_prepare_invalidates_cache_and_stages_before_import(self):
        script = (SCRIPTS / "prepare.sh").read_text()
        self.assertIn('prepare_sha256=$(sha256 "$0")', script)
        pin = '$(sha256 "$HERE/stage_python.py")'
        stage = '"$PY" -I -B "$HERE/stage_python.py" "$STDLIB"'
        self.assertTrue(pin in script, "Missing helper digest in runtime manifest")
        self.assertLess(script.index(pin), script.index('cat "$OUT/MANIFEST"'))
        self.assertLess(script.index('cp "$file" "$OUT/licenses/wheels/'), script.index(stage))
        self.assertLess(script.index(stage), script.index('"$HERE/stage_python.py" --offline-check'))
        self.assertNotIn("import searx.webapp", script)

    def test_offline_check_loads_dependencies_and_code_without_starting_web_engines(self):
        for module in ("searx", "curl_cffi", "flask", "flask_babel", "lxml", "whitenoise"):
            (self.site / module).mkdir()
            (self.site / module / "__init__.py").write_text("")
        (self.site / "lxml/etree.py").write_text("")
        (self.site / "searx/__init__.py").write_text("settings = {'search': {'formats': ['json']}}\n")
        web = self.site / "searx/webapp.py"
        web.write_text("raise RuntimeError('server started during packaging')\n")
        command = [sys.executable, "-I", "-B", "-c",
                   "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
                   "sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')",
                   str(self.site), str(HELPER), "--offline-check"]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        web.write_text("broken python!\n")
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SyntaxError", result.stderr)
        web.unlink()
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("searx.webapp", result.stderr)


class SignedWheelRecordTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="staging fixture ")
        self.addCleanup(temp.cleanup)
        self.app = Path(temp.name) / "Mference.app.staging"
        self.site = self.app / "Contents/Resources/SearXNG/runtime/python/lib/python3.12/site-packages"
        self.record = self.site / "demo-1.dist-info/RECORD"
        self.record.parent.mkdir(parents=True)
        self.module = self.site / "demo/native,1.abi3.so"
        self.module.parent.mkdir()
        original = b"\xcf\xfa\xed\xfe" + b"old"
        self.module.write_bytes(original + b" signature")
        self.other = self.site / "demo/unlisted.so"
        self.other.write_bytes(original + b" different")
        self.rows = [[str(self.module.relative_to(self.site)), self.digest(original), str(len(original))],
                     ["demo/unlisted.so", self.digest(original), str(len(original))],
                     ["demo/data.txt", "sha256=keep", "11"], ["demo-1.dist-info/RECORD", "", ""]]
        with self.record.open("w", newline="") as stream:
            csv.writer(stream).writerows(self.rows)

    @staticmethod
    def digest(data):
        return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")

    def refresh(self, *modules):
        return subprocess.run([sys.executable, "-I", "-B", str(HELPER), "--signed-records",
                               str(self.app), *map(str, modules)], capture_output=True, text=True)

    def test_only_signed_module_changes_and_repeat_is_a_noop(self):
        result = self.refresh(self.module)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = self.module.read_bytes()
        self.rows[0][1:] = [self.digest(data), str(len(data))]
        with self.record.open(newline="") as stream:
            self.assertEqual(list(csv.reader(stream)), self.rows)
        before = self.record.stat().st_mtime_ns
        self.assertEqual(self.refresh(self.module).returncode, 0)
        self.assertEqual(self.record.stat().st_mtime_ns, before)

    def test_bad_inputs_never_relabel_a_file(self):
        baseline = self.record.read_bytes()
        outside = self.app.parent / "outside.so"
        outside.write_bytes(self.module.read_bytes())
        fake = self.site / "demo/data.txt"
        fake.write_bytes(self.module.read_bytes())
        for target in [outside, fake, self.site / "demo/../unlisted.so", self.module.parent]:
            with self.subTest(target=target.name):
                self.assertNotEqual(self.refresh(self.module, target).returncode, 0)
                self.assertEqual(self.record.read_bytes(), baseline)
        self.module.write_bytes(b"not a native module")
        self.assertNotEqual(self.refresh(self.module).returncode, 0)
        self.module.unlink()
        self.module.symlink_to(outside)
        self.assertNotEqual(self.refresh(self.module).returncode, 0)
        self.assertEqual(self.record.read_bytes(), baseline)

    def test_unknown_or_duplicate_wheel_ownership_aborts_before_writing(self):
        baseline = self.record.read_bytes()
        extra = self.site / "extra.so"
        extra.write_bytes(self.module.read_bytes())
        self.assertNotEqual(self.refresh(self.module, extra).returncode, 0)
        self.assertEqual(self.record.read_bytes(), baseline)
        duplicate = self.site / "other-1.dist-info/RECORD"
        duplicate.parent.mkdir()
        duplicate.write_bytes(baseline)
        self.assertNotEqual(self.refresh(self.module).returncode, 0)
        self.assertEqual(self.record.read_bytes(), baseline)
        self.assertEqual(duplicate.read_bytes(), baseline)

    def test_refuse_linked_record_and_final_app(self):
        outside = self.app.parent / "outside.csv"
        self.record.rename(outside)
        before = outside.read_bytes()
        self.record.symlink_to(outside)
        self.assertNotEqual(self.refresh(self.module).returncode, 0)
        self.assertEqual(outside.read_bytes(), before)
        self.record.unlink()
        outside.rename(self.record)
        original = self.app
        self.app = original.with_name("Mference.app")
        original.rename(self.app)
        self.assertNotEqual(self.refresh(self.app / self.module.relative_to(original)).returncode, 0)
        self.assertEqual((self.app / self.record.relative_to(original)).read_bytes(), before)
