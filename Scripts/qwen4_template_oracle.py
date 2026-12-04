"""Write Tests/MferenceEngine/Qwen4TemplateFixtures.swift: Qwen4's GGUF chat
template and its reference renders, made by Hugging Face transformers' own
template compiler (`_compile_jinja_template`, which also handles the
`{% generation %}` tag), independently of the Swift renderer. No model or
tokenizer is downloaded or loaded.

    python Scripts/qwen4_template_oracle.py <chat_template.jinja>

The template is the `tokenizer.chat_template` metadata of
`unsloth/Qwen4-35B-A3B-GGUF` (revision baa46a43ed24a6d0a8f058087cab2cae7f4e84cd),
`UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf`. Each case names the
engine's inputs (effort and whether it came from `enable_thinking: true`
alone) and the template kwargs llama-server passes for them; the Swift test
builds its kwargs through `LlamaChatTemplate.keywordArguments`.
"""
import hashlib
import json
import sys
from pathlib import Path

from transformers.utils.chat_template_utils import _compile_jinja_template

root = Path(__file__).resolve().parents[1]
source = Path(sys.argv[1]).read_text()
render = _compile_jinja_template(source).render


def sorted_json(value):
    """JSONValue objects carry no key order; the Swift side renders them sorted."""
    if isinstance(value, dict):
        return {key: sorted_json(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [sorted_json(item) for item in value]
    return value


weather = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                   "required": ["city"]}}}


def call(call_id, city):
    return {"id": call_id, "type": "function",
            "function": {"name": "get_weather", "arguments": json.dumps({"city": city})}}


histories = {
    "single": ([{"role": "user", "content": "What is the capital of France?"}], []),
    "multi-turn": ([{"role": "user", "content": "Pick a number."},
                    {"role": "assistant", "content": "Seven.", "reasoning_content": "Any number works."},
                    {"role": "user", "content": "Double it."}], []),
    "tool-result": ([{"role": "system", "content": "Be brief."},
                     {"role": "user", "content": "Weather in Paris?"},
                     {"role": "assistant", "content": None, "reasoning_content": "Need the tool.",
                      "tool_calls": [call("c1", "Paris")]},
                     {"role": "tool", "tool_call_id": "c1", "content": "18C, sunny"}], [weather]),
    "parallel-tools": ([{"role": "user", "content": "Weather in Paris and Rome?"},
                        {"role": "assistant", "content": "", "tool_calls": [call("c1", "Paris"), call("c2", "Rome")]},
                        {"role": "tool", "tool_call_id": "c2", "content": "22C"},
                        {"role": "tool", "tool_call_id": "c1", "content": "18C"}], [weather]),
}

# (engine effort or None, effort came from the thinking switch, llama-server kwargs)
efforts = {
    "default": (None, False, {}),
    "none": ("none", False, {"enable_thinking": False}),
    "low": ("low", False, {"enable_thinking": True, "reasoning_effort": "low"}),
    "medium": ("medium", False, {"enable_thinking": True, "reasoning_effort": "high"}),
    "xhigh": ("xhigh", False, {"enable_thinking": True, "reasoning_effort": "xhigh"}),
    "switch": ("xhigh", True, {"enable_thinking": True}),
}
plan = [("single", e) for e in efforts] + [
    ("multi-turn", "default"), ("tool-result", "default"), ("tool-result", "none"),
    ("parallel-tools", "default"), ("parallel-tools", "medium")]


def template_message(message):
    value = {"role": message["role"], "content": message.get("content")}
    if message.get("tool_calls"):
        value["tool_calls"] = [{"id": c["id"], "type": "function",
                                "function": {"name": c["function"]["name"],
                                             "arguments": sorted_json(json.loads(c["function"]["arguments"]))}}
                               for c in message["tool_calls"]]
    for key in ("tool_call_id", "reasoning_content"):
        if key in message:
            value[key] = message[key]
    return value


def template_tool(tool):
    function = tool["function"]
    return {"type": "function", "function": {"name": function["name"], "description": function["description"],
                                             "parameters": sorted_json(function["parameters"])}}


def swift_raw(text):
    assert '"""####' not in text
    return '####"""\n' + text + '\n"""####'


cases = []
for history, effort in plan:
    messages, tools = histories[history]
    engine_effort, from_switch, kwargs = efforts[effort]
    context = {"messages": [template_message(m) for m in messages], "add_generation_prompt": True,
               "eos_token": "<|im_end|>", **kwargs}
    if tools:
        context["tools"] = [template_tool(t) for t in tools]
    expected = render(**context)
    effort_swift = "nil" if engine_effort is None else "." + ("off" if engine_effort == "none" else engine_effort)
    cases.append(f"""        Case(
            name: "{history}-{effort}",
            messagesJSON: {swift_raw(json.dumps(messages, ensure_ascii=False))},
            toolsJSON: {swift_raw(json.dumps(tools, ensure_ascii=False)) if tools else "nil"},
            effort: {effort_swift},
            effortFromThinkingSwitch: {"true" if from_switch else "false"},
            expected: {swift_raw(expected)}),""")

digest = hashlib.sha256(source.encode()).hexdigest()
out = root / "Tests/MferenceEngine/Qwen4TemplateFixtures.swift"
out.write_text(f"""// Generated by Scripts/qwen4_template_oracle.py. Do not edit: regenerate.
//
// `template` is the chat template of unsloth/Qwen4-35B-A3B-GGUF
// UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf (revision baa46a43),
// read from its tokenizer.chat_template metadata; SHA-256 {digest}.
// Each `expected` is that template rendered by Hugging Face transformers'
// template compiler for the case's messages, tools and llama-server kwargs.

import Mference

enum Qwen4TemplateFixtures {{
    struct Case: Sendable {{
        let name: String
        let messagesJSON: String
        let toolsJSON: String?
        let effort: QwenReasoningEffort?
        let effortFromThinkingSwitch: Bool
        let expected: String
    }}

    static let templateSHA256 = "{digest}"

    static let template = {swift_raw(source)}

    static let cases: [Case] = [
{chr(10).join(cases)}
    ]
}}
""")
print(f"wrote {out.relative_to(root)}: {len(cases)} cases, template {digest[:12]}")
