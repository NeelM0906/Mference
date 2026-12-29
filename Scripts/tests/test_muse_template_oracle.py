from pathlib import Path
import re
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import muse_template_oracle as oracle

# GGUF's fixed-size value types as struct codes, apart from the script's own table.
CODES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
NAMES = ("general.license", "tokenizer.chat_template")


def string(text):
    return struct.pack("<Q", len(text.encode())) + text.encode()


def pair(key, kind, value):
    return string(key) + struct.pack("<I", kind) + value


LICENSE = pair(NAMES[0], 8, string("apache-2.0"))
TEMPLATE = pair(NAMES[1], 8, string("{{ 'é' }}\n"))


def gguf(*pairs, version=3):
    """A header that promises 731 tensors and ends before the first."""
    return b"GGUF" + struct.pack("<IQQ", version, 731, len(pairs)) + b"".join(pairs)


class HeaderTests(unittest.TestCase):
    def read(self, data):
        with tempfile.NamedTemporaryFile() as file:
            file.write(data)
            file.flush()
            return oracle.header_strings(file.name, NAMES)

    def test_skips_other_values_and_stops_before_the_tensors(self):
        others = [pair(f"one.{kind}", kind, struct.pack("<" + code, 1)) for kind, code in CODES.items()]
        others += [pair(f"three.{kind}", 9, struct.pack("<IQ3" + code, kind, 3, 1, 1, 1))
                   for kind, code in CODES.items()]
        others += [pair("tokens", 9, struct.pack("<IQ", 8, 3) + string("a") + string("") + string("é")),
                   pair("general.name", 8, string("Muse"))]
        for version in (2, 3):
            # The empty last pair is one key more than the file holds.
            self.assertEqual(self.read(gguf(*others, LICENSE, *others, TEMPLATE, b"", version=version)),
                             {NAMES[0]: "apache-2.0", NAMES[1]: "{{ 'é' }}\n"})

    def test_refuses_corrupt_headers(self):
        good, huge = gguf(LICENSE, TEMPLATE), struct.pack("<Q", 2**63)
        for message, data in [
                ("not a GGUF file", b"GGML" + good[4:]),
                ("not a GGUF file", gguf(LICENSE, TEMPLATE, version=1)),
                ("cut short", b""),
                ("cut short", good[:-1]),
                ("cut short", gguf()[:-8] + huge),
                ("cut short", gguf(huge)),
                ("cut short", gguf(pair("name", 8, huge), LICENSE, TEMPLATE)),
                ("cut short", gguf(pair("tokens", 9, struct.pack("<I", 8) + huge), LICENSE, TEMPLATE)),
                ("cut short", gguf(pair("scores", 9, struct.pack("<I", 6) + huge), LICENSE, TEMPLATE)),
                ("unsupported GGUF type, 9", gguf(pair("nested", 9, struct.pack("<IQ", 9, 1)), LICENSE, TEMPLATE)),
                ("unsupported GGUF type, 13", gguf(pair("new", 13, b""), LICENSE, TEMPLATE)),
                ("chat_template is not a string", gguf(LICENSE, pair(NAMES[1], 4, bytes(4)))),
                ("has no tokenizer.chat_template", gguf(LICENSE))]:
            with self.subTest(message=message, data=data), self.assertRaisesRegex(ValueError, message):
                self.read(data)

    def test_reads_no_further_than_the_cap(self):
        data = gguf(pair("name", 8, string("x" * 100)), LICENSE, TEMPLATE)
        with patch.object(oracle, "MAX_HEADER", len(data)):
            self.assertEqual(self.read(data)[NAMES[0]], "apache-2.0")
        with patch.object(oracle, "MAX_HEADER", len(data) - 1), self.assertRaisesRegex(ValueError, "cut short"):
            self.read(data)


class FixtureTests(unittest.TestCase):
    def test_the_committed_fixture_is_the_scripts(self):
        # All but the excerpt and the renders, which only `--check` can make: it needs the model file.
        committed = oracle.FIXTURE.read_bytes().decode()
        excerpt, _, chat, _, _, tools = re.findall(r'####"""\n(.*?)\n"""####', committed, re.S)
        self.assertEqual(oracle.fixture(excerpt, {"chat": chat, "tools": tools}).decode(), committed)


if __name__ == "__main__":
    unittest.main()
