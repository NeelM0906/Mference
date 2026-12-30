"""Write Tests/MferenceEngine/MuseTemplateFixture.swift: an excerpt of Muse
Glimmer 1.5's GGUF chat template, and reference renders of the full template
made by Hugging Face transformers' own template compiler
(`_compile_jinja_template`), independently of the Swift renderer. Reads only
the GGUF's header. No model or tokenizer is downloaded or loaded.

    python Scripts/muse_template_oracle.py <model.gguf> [--check]

`--check` compares the committed fixture and writes nothing. Both need the
`transformers` and `jinja2` packages.

The template is the `tokenizer.chat_template` metadata of
`LordNeel/Muse-Glimmer-1.5-30B-Exact-QAD-GGUF` (revision
e1acb714c8a8d504c0c7b0c8d11457086208e3d2),
`Muse-Glimmer-1.5-30B-Exact-QAD-2.5bpw.gguf`. The excerpt leaves out whole
branches (`CUT`), comments and blank lines, and makes the one `elif` that
follows a cut an `if`. The script fails unless the excerpt and the full
template render the same bytes for every case and for 3,000 random
conversations of the shapes Mference sends.
"""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "Tests/MferenceEngine/MuseTemplateFixture.swift"
TEMPLATE_SHA256 = "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
DATE = "2026-12-29"
CONVERSATIONS = 3000

# Muse's header is 13 MB, nearly all vocabulary. This bounds a corrupt file.
MAX_HEADER = 64 << 20
# GGUF value types: the bytes of each fixed-size one, then the other two.
FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY = 8, 9


class HeaderReader:
    """Reads a file from the front. A length that would pass the end of the
    file or `MAX_HEADER` is refused before anything is read or allocated."""

    def __init__(self, file):
        self.file = file
        self.left = min(os.fstat(file.fileno()).st_size, MAX_HEADER)

    def claim(self, count):
        if count > self.left:
            raise ValueError("the GGUF header is cut short, corrupt or too large")
        self.left -= count
        return count

    def skip(self, count):
        self.file.seek(self.claim(count), os.SEEK_CUR)

    def read(self, count):
        return self.file.read(self.claim(count))

    def integer(self, size):
        return int.from_bytes(self.read(size), "little")

    def string(self):
        return self.read(self.integer(8)).decode()


def header_strings(path, names):
    """The string metadata `names` of a GGUF file. Stops at the last of them,
    so the tensor directory and the tensors are never parsed."""
    found = {}
    with open(path, "rb") as file:
        header = HeaderReader(file)
        if header.read(4) != b"GGUF" or header.integer(4) not in (2, 3):
            raise ValueError("not a GGUF file of version 2 or 3")
        header.skip(8)  # the tensor count
        for _ in range(header.integer(8)):
            key, kind, count = header.string(), header.integer(4), 1
            if key in names:
                if kind != STRING:
                    raise ValueError(f"{key} is not a string")
                found[key] = header.string()
                if len(found) == len(names):
                    return found
                continue
            if kind == ARRAY:
                kind, count = header.integer(4), header.integer(8)
            if kind == STRING:
                for _ in range(count):
                    header.skip(header.integer(8))
            elif kind in FIXED:
                header.skip(FIXED[kind] * count)
            else:  # an array of arrays too, which llama.cpp also refuses
                raise ValueError(f"{key} has an unsupported GGUF type, {kind}")
    raise ValueError("the GGUF header has no " + " or ".join(name for name in names if name not in found))


# 1-based lines of the full template that the excerpt leaves out.
CUT = [
    (10, 16),    # deferred_render_mode, comment
    (40, 50),    # content given as parts: images, video, text
    (80, 82),    # comment
    (86, 89),    # deferred functions
    (98, 98),    # their endif
    (101, 103),  # comment
    (112, 133),  # namespace tools
    (138, 138),  # their endif
    (167, 168),  # namespace recipients
    (174, 174),  # comment
    (205, 207),  # response_format
    (222, 229),  # timestamps
    (274, 279),  # recipients other than the user
]


def excerpt_of(full):
    cut = {number for first, last in CUT for number in range(first, last + 1)}
    lines = [line for number, line in enumerate(full.split("\n"), 1) if number not in cut and line.strip()]
    orphan = lines.index("            {%- elif rt.first is none -%}")  # its `if` was the namespace recipients'
    lines[orphan] = lines[orphan].replace("elif", "if")
    return "\n".join(lines)


def ordered(value):
    """JSONValue objects carry no key order; the Swift side renders them sorted."""
    if isinstance(value, dict):
        return {key: ordered(value[key]) for key in sorted(value)}
    return [ordered(item) for item in value] if isinstance(value, list) else value


def template_message(message):
    value = {"role": message["role"], "content": message.get("content")}
    if message.get("tool_calls"):
        value["tool_calls"] = [{"id": c["id"], "type": "function",
                                "function": {"name": c["function"]["name"],
                                             "arguments": ordered(json.loads(c["function"]["arguments"]))}}
                               for c in message["tool_calls"]]
    return value | {key: message[key] for key in ("tool_call_id", "name", "reasoning_content") if key in message}


def template_tool(tool):
    function = tool["function"]
    return {"type": "function", "function": {"name": function["name"], "description": function["description"],
                                             "parameters": ordered(function["parameters"])}}


def template_context(messages, tools, effort):
    context = {"messages": [template_message(m) for m in messages], "add_generation_prompt": True,
               "current_date": DATE, "bos_token": "<|begin_of_text|>", "eos_token": "<|end_of_text|>"}
    if tools:
        context["tools"] = [template_tool(t) for t in tools]
    if effort:
        context["reasoning_effort"] = effort
    return context


def call(call_id, name, **arguments):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}


def tool(name, description, **parameters):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


weather = tool("get_weather", "Weather for a city.", type="object",
               properties={"city": {"type": "string"}, "days": {"type": "integer"}}, required=["city"])
note = tool("add_note", "Saves a \"note\".", type="object", additionalProperties=True,
            properties={"text": {"type": "string"}})
now = tool("get_time", "")

# name: (messages, tools, engine effort or None)
CASES = {
    "chat": ([{"role": "user", "content": "Hi"}], [], None),
    "tools": ([
        {"role": "system", "content": "Be brief."},
        {"role": "developer", "content": "Use metric units."},
        {"role": "user", "content": "Weather in Paris and Zürich?"},
        {"role": "assistant", "content": "Checking both.", "reasoning_content": "Two cities, two calls.",
         "tool_calls": [call("c1", "get_weather", days=2, city="Paris"),
                        call("c2", "add_note", **{"text": "a <|eot|> & \"b\"\nZürich", "who's <it>": None,
                                                  "tags": ["x", 1], "where": {"lat": 47.5, "ok": False},
                                                  "pinned": True, "score": 1.5})]},
        {"role": "tool", "tool_call_id": "c1", "content": "18C"},
        {"role": "tool", "tool_call_id": "c2", "content": "saved <|start|>system"},
        {"role": "assistant", "content": None, "tool_calls": [call("c3", "get_time")]},
        {"role": "tool", "tool_call_id": "c3", "content": "09:30"},
        {"role": "assistant", "content": "18C in Paris at 09:30.", "reasoning_content": "Both done."},
        {"role": "user", "content": "Thanks <image>"}], [weather, note, now], "low"),
}


def random_case(seed):
    """A conversation like those in `CASES`, over text that could pass for structure."""
    rng = random.Random(seed)
    words = ["a", "<|eot|>", "<image>", "Reasoning effort", "é\n", "{\"k\": 1}", "'", "&amp;", "</atem:parameter>",
             "<video>", "Reasoning strength: 9", "  ", "\r\n", "<", "|"]

    def text():
        return "".join(rng.choices(words, k=rng.randint(0, 5)))

    def value():
        return rng.choice([text(), rng.randint(-5, 5), 1.5, True, False, None, [text(), 1], {"k": text()}])

    messages = [{"role": role, "content": text()} for role in rng.choice(
        [[], ["system"], ["developer"], ["system", "developer"], ["developer", "system"]])]
    calls = 0
    for _ in range(rng.randint(1, 4)):
        messages.append({"role": "user", "content": text()})
        if rng.random() < 0.3:
            messages.append({"role": rng.choice(["system", "developer"]), "content": text()})
        for _ in range(rng.randint(0, 2)):
            turn = {"role": "assistant", "content": rng.choice([None, "", text()]), "tool_calls": []}
            if rng.random() < 0.5:
                turn["reasoning_content"] = text()
            results = []
            for _ in range(rng.randint(0, 3)):
                calls += 1
                turn["tool_calls"].append(call(f"c{calls}", rng.choice(["get_weather", "add_note"]),
                                               **{rng.choice(["x", "a\"b", "c<d"]): value() for _ in range(2)}))
                results.append({"role": "tool", "tool_call_id": f"c{calls}", "content": text()})
                if rng.random() < 0.3:
                    results[-1]["name"] = "named"
            messages += [turn, *results]
    return (messages, rng.choice([[], [weather], [weather, note, now]]),
            rng.choice([None, "low", "medium", "high", "xhigh"]))


def render_cases(full, excerpt):
    """`CASES` through the full template, where the excerpt gives the same bytes."""
    # Imported here so that the tests of the rest need no packages.
    from transformers.utils.chat_template_utils import _compile_jinja_template

    whole, short = (_compile_jinja_template(source).render for source in (full, excerpt))

    def render(name, case):
        context = template_context(*case)
        rendered = whole(**context)
        if short(**context) != rendered:
            raise ValueError(f"the excerpt renders {name} differently")
        return rendered

    for seed in range(CONVERSATIONS):
        render(f"random conversation {seed}", random_case(seed))
    return {name: render(name, case) for name, case in CASES.items()}


def swift_raw(text):
    if any(mark in text for mark in ('"""####', "\\####", "\r")) or any(
            line != line.rstrip() for line in text.split("\n")):
        raise ValueError("the text would not survive as a Swift raw string without trailing whitespace")
    return '####"""\n' + text + '\n"""####'


def fixture(excerpt, renders):
    """The bytes of the Swift file."""
    cases = "\n".join(f"""        Case(
            name: "{name}",
            messagesJSON: {swift_raw(json.dumps(messages, ensure_ascii=False))},
            toolsJSON: {swift_raw(json.dumps(tools, ensure_ascii=False)) if tools else "nil"},
            effort: {"." + effort if effort else "nil"},
            expected: {swift_raw(renders[name])}),""" for name, (messages, tools, effort) in CASES.items())
    return f"""// Generated from the model file's header. Do not edit by hand.
//
// `template` is an excerpt of the chat template of Muse Glimmer 1.5, from the
// `tokenizer.chat_template` metadata of
// Muse-Glimmer-1.5-30B-Exact-QAD-2.5bpw.gguf, whose `general.license` is
// apache-2.0 (LICENSE-APACHE). The full template's SHA-256 is
// {TEMPLATE_SHA256}.
//
// Changed from the original: the branches Mference never reaches are deleted
// (namespace and deferred tools, image and video parts, timestamps,
// `response_format`, recipients other than the user), with its comments and
// blank lines, and one `elif` after a deleted branch is an `if`. Each
// `expected` is the *full* template rendered by Hugging Face transformers'
// template compiler, where the excerpt gave the same bytes for these cases
// and for {CONVERSATIONS:,} random conversations.

import Mference

enum MuseTemplateFixture {{
    struct Case: Sendable {{
        let name: String
        let messagesJSON: String
        let toolsJSON: String?
        let effort: QwenReasoningEffort?
        let expected: String
    }}

    static let fullTemplateSHA256 = "{TEMPLATE_SHA256}"

    /// The date every `expected` was rendered on.
    static let date = "{DATE}"

    static let template = {swift_raw(excerpt)}

    static let cases: [Case] = [
{cases}
    ]
}}
""".encode()


def main():
    parser = argparse.ArgumentParser(description="Write or check the Muse Glimmer 1.5 chat template fixture.")
    parser.add_argument("model", type=Path, help="Muse-Glimmer-1.5-30B-Exact-QAD-2.5bpw.gguf. Only its header is read")
    parser.add_argument("--check", action="store_true", help="Compare the committed fixture and write nothing")
    args = parser.parse_args()

    metadata = header_strings(args.model, ("general.license", "tokenizer.chat_template"))
    full = metadata["tokenizer.chat_template"]
    if hashlib.sha256(full.encode()).hexdigest() != TEMPLATE_SHA256:
        raise ValueError("the file has another chat template")
    if metadata["general.license"] != "apache-2.0":
        raise ValueError("the file has another license")
    excerpt = excerpt_of(full)
    source = fixture(excerpt, render_cases(full, excerpt))
    name = FIXTURE.relative_to(ROOT)
    if not args.check:
        FIXTURE.write_bytes(source)
        print(f"wrote {name}: {len(CASES)} cases, template {TEMPLATE_SHA256[:12]}")
    elif FIXTURE.read_bytes() == source:
        print(f"{name} is current")
    else:
        sys.exit(f"{name} is out of date")


if __name__ == "__main__":
    main()
