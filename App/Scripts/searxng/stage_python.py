"""Prepare a fresh SearXNG Python tree before the import check and signing."""
import base64
import compileall
import csv
import hashlib
from pathlib import Path
import py_compile
import re
import shutil
import sys


def clean_wheels(site):
    # pip --target puts console entry points in site-packages/bin but may
    # record them relative to the temporary installation scheme (../../bin).
    # The app imports packages directly. Keep package-local bin/ and licenses.
    scripts = site / "bin"
    if scripts.exists():
        shutil.rmtree(scripts)
    for dist in site.glob("*.dist-info"):
        if dist.is_symlink():
            raise ValueError("Unexpected linked wheel metadata")
        url = dist / "direct_url.json"
        url.unlink(missing_ok=True)
        record = dist / "RECORD"
        if not record.exists():
            continue
        if record.is_symlink():
            raise ValueError("Unexpected linked wheel record")
        with record.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        kept = [row for row in rows if row[0] != f"{dist.name}/direct_url.json"
                and not re.fullmatch(r"(?:\.\./)*bin/.+", row[0])]
        if kept != rows:
            with record.open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerows(kept)


def stage(stdlib):
    root = stdlib.parents[2]
    site = stdlib / "site-packages"
    if (not root.name.startswith(".runtime-build.") or root.is_symlink()
            or stdlib.parent != root / "python" / "lib" or not site.is_dir()
            or any(p.is_symlink() for p in (root / "python", stdlib.parent, stdlib, site))):
        raise ValueError("Expected a temporary SearXNG Python tree")
    clean_wheels(site)
    # Replace cached code even when source timestamps match. Remove alternate
    # optimization caches too. Leave standalone bytecode-only packages intact.
    for cache in stdlib.rglob("__pycache__"):
        if cache.is_dir() and not cache.is_symlink():
            for pyc in cache.glob("*.pyc"):
                pyc.unlink()
    if not compileall.compile_dir(str(stdlib), force=True, quiet=1, rx=re.compile(r"lib2to3/tests"),
                                  stripdir=str(root), prependdir="SearXNG/runtime",
                                  invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH):
        raise SystemExit("Could not compile the bundled Python runtime")


def refresh_signed_records(app, modules):
    """Called with the exact wheel extensions just signed by bundle.sh."""
    if (app.name != "Mference.app.staging" or app.is_symlink() or not modules
            or (app / "Contents/_CodeSignature").exists()):
        raise ValueError("Expected an unsealed staging app and signed modules")
    root = app.resolve(strict=True)

    def check_regular(path):
        relative = path.relative_to(app)
        if (".." in relative.parts or path.resolve(strict=True) != root / relative
                or not path.is_file() or path.stat().st_nlink != 1):
            raise ValueError("Expected a regular file inside the staging app")

    lib = app / "Contents/Resources/SearXNG/runtime/python/lib"
    site, = lib.glob("python3.*/site-packages")
    updates = {}
    for module in modules:
        check_regular(module)
        name = module.relative_to(site).as_posix()
        data = module.read_bytes()
        # 64-bit Mach-O and universal Mach-O containers.
        if module.suffix != ".so" or data[:4] not in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
            raise ValueError("Expected a native extension")
        value = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        updates[name] = ["sha256=" + value, str(len(data))]

    # Check ownership before modifying any wheel. Never use RECORD paths to
    # open files or attest to a module absent from the signer's list.
    edits = []
    seen = set()
    for record in site.glob("*.dist-info/RECORD"):
        check_regular(record)
        with record.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        changed = False
        for row in rows:
            if row[0] not in updates:
                continue
            if (row[0] in seen or len(row) != 3 or not re.fullmatch(r"sha256=[a-zA-Z0-9_-]{43}", row[1])
                    or not row[2].isdigit()):
                raise ValueError("Unexpected signed extension record")
            seen.add(row[0])
            if row[1:] != updates[row[0]]:
                row[1:] = updates[row[0]]
                changed = True
        if changed:
            edits.append((record, rows))
    if seen != updates.keys():
        raise ValueError("Signed extension missing from wheel records")
    for record, rows in edits:
        with record.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(rows)


def offline_check():
    """Load native dependencies and compile the entry point without running it."""
    from importlib.util import find_spec
    import curl_cffi, flask, flask_babel, lxml.etree, whitenoise  # noqa: F401
    import searx

    if "json" not in searx.settings["search"]["formats"]:
        raise ValueError("Bundled search needs JSON responses")
    spec = find_spec("searx.webapp")
    if spec is None or spec.loader is None or spec.loader.get_code(spec.name) is None:
        raise ImportError("No loadable searx.webapp module")


if __name__ == "__main__":
    if sys.argv[1] == "--offline-check":
        offline_check()
    elif sys.argv[1] == "--signed-records":
        refresh_signed_records(Path(sys.argv[2]), [Path(arg) for arg in sys.argv[3:]])
    else:
        stage(Path(sys.argv[1]))
