#!/usr/bin/env python3
"""Compare two local MferenceServer release directories on the same GGUF.

Run one loopback server at a time. A fresh prompt must have zero cached tokens.
Tool calls are checked against synthetic data and never executed.
No model installation, app launch, remote scoring or updates.
"""
import argparse
import ctypes
import datetime
from functools import partial
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time

from server_stream_bench import stream_completion

ROOT = Path(__file__).resolve().parents[1]
CASES = {"chat": 160, "mail": 320, "meeting": 384, "document": 256, "files": 320}
# API ID, ProductWeights entries, RAM floor in GiB and default reasoning effort.
# A default other than "none" marks a template that cannot turn reasoning off.
# Pico stays on its template's default. The engine does not recognize the think
# markers of its lower efforts, so their reasoning would count as visible text.
MODELS = {
    "gemma": ("gemma4-12b-mference-v2-r4-q4_k_m", ["gemmaR4"], 16, "none"),
    "mini": ("minicpm5-15b-a2.5b-q4_k_m", ["miniCPM15"], 16, "none"),
    "swift": ("swift-qwen4-35b-a3b-iq2_s", ["swiftQwen4", "swiftQwen4Table", "swiftQwen4CompactTable"],
              32, "none"),
    "pico": ("k2-horizon-3.7b-pareto-q5_k_m", ["k2HorizonPareto"], 8, "template"),
    "muse": ("muse-glimmer-1.5-30b-exact-qad-2.5bpw", ["museGlimmerExactQAD"], 32, "low"),
}
# Reasoning choices and the reply limit each gets in a complete run. "template" sends
# no effort. Its default level reasons for longer, within the 8,192-token context.
EFFORTS = {"none": 2048, "low": 2048, "template": 4096}
PHASES = ("prefill", "decode", "ttft", "visible", "wall")
# With the visible text, everything two runs must share before their times compare.
WORK = ("finish_reason", "prompt_tokens", "cached_tokens", "completion_tokens",
        "reasoning_tokens", "visible_tokens", "reasoning_sha256", "tool_calls")
OPTIONAL_WORK = ("reasoning_tokens", "visible_tokens")
# Chat-template control text of the supported models.
MARKUP = re.compile(r"<\|[\w|]+>|<\w+\|>|</?(?:atem:|ifm\||think>)")
WATCH = (r"MferenceServer|MferencePackageTests|swiftpm-testing-helper|mlx_lm|mlx-lm|"
         r"R4ServerDiagnostic|Mference.*\.app/Contents/MacOS/Mference|MferenceSmoke|llama-server|^Mference$|MferenceMac")


def schedule(rounds):
    for number in range(1, rounds + 1):
        for side in (("control", "candidate") if number % 2 else ("candidate", "control")):
            yield number, side


def workload(name):
    folder = ROOT / "docs/benchmark-prompts"
    community = {"document": "long-synthesis", "chat": "short-explanation"}
    if name in community:
        path = folder / "real-generation-v1" / (community[name] + ".json")
    elif name in CASES:
        path = folder / "everyday-v1" / (name + ".json")
    else:
        raise ValueError(name)
    return json.loads(path.read_text())


def pins(model):
    """Use the same immutable identities as the app."""
    swift = (ROOT / "Sources/MferenceEngine/ProductWeights.swift").read_text()
    files = []
    for label in MODELS[model][1]:
        item = re.search(r'let ' + label + r'\s*=\s*File\(\s*fileName:\s*"([^"/]+)",'
                         r'\s*sizeBytes:\s*([\d_]+),\s*sha256:\s*"([a-f0-9]{64})"\s*\)', swift)
        if not item:
            raise ValueError(f"Missing file identity for {label}")
        files.append((item[1], int(item[2]), item[3]))
    return files


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_weights(library, model):
    files = pins(model)
    if model == "swift":
        # The loader probes the numbered shard whenever it is present.
        main, original, compact = files
        table = library / original[0]
        files = [main, original if table.exists() else compact]
    for name, size, expected in files:
        path = library / name
        if path.stat().st_size != size or sha(path) != expected:
            raise RuntimeError(f"File length or digest mismatch for {name}")
    return files


def check_counts(row, *, reuse=False):
    """Client and server must agree on the work done. Only a reuse run may have cached tokens."""
    t, cached = row["server_timings"], row["cached_tokens"]
    if (not t or (cached and not reuse) or t["cache_n"] != cached or
            t["prompt_n"] != row["prompt_tokens"] - cached or t["prompt_n"] <= 0 or
            t["predicted_n"] != row["completion_tokens"] or t["predicted_n"] < 2 or
            not all(math.isfinite(x) and x > 0 for x in
                    (t["prompt_ms"], t["predicted_ms"], row["ttft_s"], row["total_s"]))):
        raise ValueError("Unexpected cached tokens, token counts or timings")


def check_sample(row, *, complete=False, hidden_only=False):
    """Require visible text. With hidden_only, a reply cut off inside its reasoning also passes."""
    capped = row["finish_reason"] == "length"
    if complete and capped:
        raise ValueError("Answer truncated at the output limit")
    check_counts(row)
    if (row["finish_reason"] not in ("stop", "length") or
            not (row["content"].strip() or (hidden_only and capped and row["reasoning_chars"]))):
        raise ValueError("Expected a visible answer")


def check_turn(row, turn, *, reuse=False):
    """Reject a wrong call or argument, and an answer that misses a fact from the tool result."""
    check_counts(row, reuse=reuse)
    if "call" in turn:
        # Compare as JSON, where true and 1 differ.
        valid = row["finish_reason"] == "tool_calls" and (
            json.dumps(row["tool_calls"], sort_keys=True) == json.dumps([turn["call"]], sort_keys=True))
    else:
        valid = row["finish_reason"] == "stop" and not row["tool_calls"] and all(
            re.search(fact, row["content"]) for fact in turn["answer"])
    if not valid:
        raise ValueError(f"Expected {turn.get('call') or turn['answer']} and a natural stop")


def work_value(row, key):
    return row.get(key) if key in OPTIONAL_WORK else row[key]


def mismatches(a, b, *, hidden=False):
    """Name the parts that differ. Reasoning nobody asked for never matches."""
    return [key for key in ("content", "reasoning_chars", *WORK)
            if work_value(a, key) != work_value(b, key) or (key == "reasoning_chars" and a[key] and not hidden)]


def same_work(a, b, *, hidden=False):
    return not mismatches(a, b, hidden=hidden)


def elapsed(row, phase):
    """Server phases are in milliseconds. Client times are in seconds from sending the request."""
    if phase in ("prefill", "decode"):
        return row["server_timings"]["prompt_ms" if phase == "prefill" else "predicted_ms"]
    if phase == "visible" and row["tool_calls"]:
        return row["tool_call_s"]
    return row[{"ttft": "ttft_s", "visible": "visible_s", "wall": "total_s"}[phase]]


def check_build(state, side, info):
    """Allow shader-only comparisons while keeping each release fixed."""
    host = {k: info[k] for k in ("macOS", "chip", "ram", "gpu", "weights")}
    build = (info["server"], info["kernels"])
    other = "control" if side == "candidate" else "candidate"
    if state.setdefault("host", host) != host or state.get(side, build) != build:
        raise ValueError("Host, model or build changed between trials")
    if state.get(other) == build:
        raise ValueError("Control and candidate have identical servers and Metal resources")
    state[side] = build


def compare(pair, *, hidden=False, check=check_sample):
    a, b = pair["control"], pair["candidate"]
    if not a or a.keys() != b.keys():
        raise ValueError("Missing trial or unmatched workload")
    totals = {key: [0, 0] for key in PHASES}
    cases = {}
    for name in a:
        for row in (a[name], b[name]):
            check(row)
        differs = mismatches(a[name], b[name], hidden=hidden)
        exact = not differs
        row = a[name]
        cases[name] = {
            "exact": exact, "differs": differs, "timings": {},
            "content_sha256": hashlib.sha256(row["content"].encode("utf-8")).hexdigest(),
            **{k: work_value(row, k) for k in WORK},
        }
        for phase, times in totals.items():
            values = []
            for i, row in enumerate((a[name], b[name])):
                value = elapsed(row, phase)
                values.append(value)
                times[i] += value
            cases[name]["timings"][phase] = values
            cases[name][phase] = values[0] / values[1] if exact else None
    exact = all(row["exact"] for row in cases.values())
    return {"exact": exact, "by_case": cases,
            **{phase: a / b if exact else None for phase, (a, b) in totals.items()}}


def summarize(pairs):
    """Median of matched time ratios. Display medians of raw rates separately."""
    if not pairs or not all(p["exact"] for p in pairs):
        raise ValueError("Require identical answers, stops and token counts in all pairs")
    first = pairs[0]["by_case"]
    keys = (*WORK, "content_sha256")
    if any(p["by_case"].keys() != first.keys() or
           any(work_value(p["by_case"][name], k) != work_value(first[name], k) for name in first for k in keys)
           for p in pairs):
        raise ValueError("Workloads or answers changed across rounds")

    def stats(names):
        result = {}
        counts = {"prefill": "prompt_tokens", "decode": "completion_tokens"}
        if any(first[name]["cached_tokens"] for name in names):
            # Reused tokens earn no prefill rate. Show how long the new ones took.
            del counts["prefill"]
        for phase in PHASES:
            count = counts.get(phase)
            times = [[sum(p["by_case"][name]["timings"][phase][i] for name in names)
                      for i in (0, 1)] for p in pairs]
            ratios = [a / b for a, b in times]
            item = dict(median_ratio=statistics.median(ratios), min_ratio=min(ratios),
                        max_ratio=max(ratios), unit="tokens/s" if count else "ms" if phase == "prefill" else "s")
            for i, side in enumerate(("control", "candidate")):
                tokens = sum(first[name][count] for name in names) if count else None
                item[side] = statistics.median(tokens * 1000 / t[i] if count else t[i] for t in times)
            result[phase] = item
        return result

    return dict(rounds=len(pairs), **stats(first), by_case={
        name: {**{k: work_value(first[name], k) for k in keys}, **stats([name])} for name in first
    })


def check_pids(pids, ours):
    if pids != ([] if ours is None else [ours]):
        raise RuntimeError(f"Unexpected model processes {pids}. Leaving other processes alone.")


def cmd(*args):
    return subprocess.check_output(args, text=True).strip()


def footprint(pid):
    """Darwin <sys/resource.h> RUSAGE_INFO_V4, lifetime peak includes warmup."""
    class Usage(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16),
                    ("cpu", ctypes.c_uint64 * 4),
                    ("pageins", ctypes.c_uint64),
                    ("wired", ctypes.c_uint64),
                    ("resident", ctypes.c_uint64),
                    ("physical", ctypes.c_uint64),
                    ("lifetime", ctypes.c_uint64 * 8),
                    ("disk_read", ctypes.c_uint64),
                    ("counters", ctypes.c_uint64 * 11),
                    ("peak", ctypes.c_uint64),
                    ("rest", ctypes.c_uint64 * 6)]

    usage = Usage()
    system = ctypes.CDLL(None, use_errno=True)
    if system.proc_pid_rusage(pid, 4, ctypes.byref(usage)):
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    return dict(physical_bytes=usage.physical, peak_physical_bytes=usage.peak,
                resident_bytes=usage.resident, wired_bytes=usage.wired, pageins=usage.pageins,
                disk_read_bytes=usage.disk_read)


def external_cpu(sample, ours):
    """Snapshot of ps %CPU outside this server. Never record process identifiers."""
    if not sample.strip():
        raise ValueError("Missing CPU usage snapshot")
    total = 0.0
    for line in sample.splitlines():
        pid, percent = line.split()
        value = float(percent)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid CPU usage snapshot")
        if int(pid) != ours:
            total += value
    return round(total, 2)


def conditions(ours=None, baseline_swap=None):
    processes = subprocess.run(["pgrep", "-fl", WATCH], text=True, capture_output=True)
    if processes.returncode not in (0, 1):
        raise RuntimeError("pgrep failed")
    check_pids([int(line.split()[0]) for line in processes.stdout.splitlines()], ours)
    pressure = cmd("memory_pressure", "-Q")
    percent = int(re.search(r"free percentage: (\d+)%", pressure)[1])
    level = int(cmd("sysctl", "-n", "kern.memorystatus_vm_pressure_level"))
    power = cmd("pmset", "-g", "batt")
    if level != 1 or percent < (26 if ours is None else 10) or "AC Power" not in power or "discharging" in power:
        raise RuntimeError(f"Unsafe conditions. Pressure {level}, {pressure}, {power}")
    swap = cmd("sysctl", "-n", "vm.swapusage")
    swap_mb = float(re.search(r"used = ([0-9.]+)M", swap)[1])
    if baseline_swap is not None and swap_mb - baseline_swap > 16:
        raise RuntimeError(f"Swap grew by {swap_mb - baseline_swap:.1f} MiB during the trial")
    return dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(), swap_mb=swap_mb,
                free_percent=percent, pressure_level=level, power=power, swap=swap,
                external_cpu_percent=external_cpu(cmd("ps", "-A", "-o", "pid=,pcpu="), ours),
                thermal=cmd("pmset", "-g", "therm"), uptime=cmd("uptime"))


def admission_sample(args):
    """Keep the lowest observed pre-launch swap usage across both builds and every round."""
    prior = getattr(args, "swap_baseline_mb", None)
    sample = conditions(baseline_swap=prior)
    current = sample["swap_mb"]
    args.swap_baseline_mb = current if prior is None else min(prior, current)
    return sample


def preflight(server, args):
    if any(k.startswith(("MFERENCE_", "LLAMA_", "GGML_")) for k in os.environ):
        raise RuntimeError("Unset engine overrides before benchmarking")
    version = cmd("sw_vers", "-productVersion")
    swift = cmd("swift", "--version")
    swift_version = re.search(r"Swift version (\d+)\.(\d+)", swift)
    if (int(version.split(".")[0]) < 26 or not swift_version or
            tuple(map(int, swift_version.groups())) < (6, 2)):
        raise RuntimeError("Requires macOS 26+ and Swift 6.2+")
    ram = int(cmd("sysctl", "-n", "hw.memsize"))
    free = shutil.disk_usage(args.out).free
    if ram < MODELS[args.model][2] * 2**30 or free < 16 * 2**30:
        raise RuntimeError("Insufficient physical RAM or free scratch space")
    low = cmd("pmset", "-g", "custom").split("AC Power:")[-1].split("UPS Power:")[0]
    if not re.search(r"lowpowermode\s+0", low):
        raise RuntimeError("Disable low power mode for the paired run")
    if not server.is_file() or not os.access(server, os.X_OK):
        raise FileNotFoundError(f"Expected executable {server}")
    resources = server.parent / "Mference_LlamaCpp.bundle/Contents/Resources"
    kernels = [p for p in sorted(resources.rglob("*")) if p.suffix in (".metal", ".h", ".metallib")]
    if not kernels:
        raise RuntimeError("Missing Metal resource bundle")
    before_verification = admission_sample(args)
    chip = cmd("sysctl", "-n", "machdep.cpu.brand_string")
    gpu = [s.strip() for s in cmd("system_profiler", "SPDisplaysDataType").splitlines()
           if "Total Number of Cores" in s or "Chipset Model" in s]
    binary = sha(server)
    resources_sha = {str(p.relative_to(resources)): sha(p) for p in kernels}
    weights = check_weights(args.library, args.model)
    before = admission_sample(args)
    return dict(macOS=version, swift=swift, ram=ram, disk_free=free, chip=chip, gpu=gpu,
                server=binary, kernels=resources_sha, weights=weights,
                before_verification=before_verification, before=before, swap_baseline_mb=args.swap_baseline_mb)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def gguf_options(model, app_gguf):
    """Keep discovery and the server launch on the same profile on both sides."""
    if app_gguf or model == "swift":
        # The app uses a single target with Q8 KV on the 32 GiB Swift-Qwen4 tier.
        return ["--app-gguf"], 32768
    return ["--max-context", "8192"], 8192


def stop_server(proc, info):
    """Reap only the child this run started. Preserve any earlier error."""
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
    try:
        info["exit"] = proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        info["shutdown_error"] = "Server did not stop on SIGINT"
        info.setdefault("error", info["shutdown_error"])
        proc.terminate()
        try:
            info["exit"] = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            info["shutdown_error"] += " or SIGTERM"
            proc.kill()
            info["exit"] = proc.wait()


def wait_ready(proc, port, model_id, advertised):
    deadline = time.monotonic() + 40
    while proc.poll() is None and time.monotonic() < deadline:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/v1/models")
            response = conn.getresponse()
            body = json.loads(response.read())
            if response.status != 200 or not any(item["id"] == model_id and item["engine"] == "llama.cpp"
                    and item["max_model_len"] == advertised for item in body["data"]):
                raise RuntimeError("The pinned GGUF was not advertised at the requested context")
            return
        except ConnectionRefusedError:
            time.sleep(0.15)
        finally:
            conn.close()
    raise RuntimeError("Loopback server exited or did not start")


def run(side, output, args, builds):
    model_id = MODELS[args.model][0]
    server = getattr(args, side).resolve() / "MferenceServer"
    output.mkdir()
    info = preflight(server, args)
    check_build(builds, side, info)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    context_args, advertised = gguf_options(args.model, args.app_gguf)
    argv = [str(server), "--library", str(args.library.resolve()), "--port", str(port),
            *context_args, "--prompt-cache-mode", args.prompt_cache]
    info["argv"] = argv
    write(output / "setup.json", info)
    results = {}
    with (output / "server.log").open("w") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            swap_mb = info["swap_baseline_mb"]
            wait_ready(proc, port, model_id, advertised)
            for name, body in args.requests.items():
                turn = args.turns.get(name, {})
                if "result" in turn:
                    # The previous request was the call this one answers.
                    body = follow_up(body, row, "".join(hidden), turn["result"])
                before = conditions(proc.pid, swap_mb)
                write(output / (name + "-request.json"), without_reasoning(body))
                hidden = []
                row = stream_completion("127.0.0.1", port, body, 360, hidden)
                row.update(before=before, after=conditions(proc.pid, swap_mb), memory=footprint(proc.pid))
                write(output / (name + ".json"), row)
                if turn:
                    check_turn(row, turn, reuse=args.prompt_cache != "off")
                else:
                    check_sample(row, complete=args.complete and name != "warmup",
                                 hidden_only=name == "warmup" and args.reasoning_effort != "none")
                if args.reasoning_effort != "none" and MARKUP.search(row["content"]):
                    raise ValueError("Template markup reached the visible answer")
                t, visible = row["server_timings"], elapsed(row, "visible")
                print(output.name, name, row["finish_reason"], t["prompt_n"], f"+{t['cache_n']} cached", t["predicted_n"],
                      "%.2f pp/s %.2f tg/s %.3f s to output %s to text or call %.3f s wall" %
                      (t["prompt_per_second"], t["predicted_per_second"], row["ttft_s"],
                       "-" if visible is None else "%.3f s" % visible, row["total_s"]), flush=True)
                if name != "warmup":
                    results[name] = row
        except BaseException as e:
            info["error"] = repr(e)
            raise
        finally:
            try:
                stop_server(proc, info)
            finally:
                write(output / "setup.json", info)
        if info["exit"] not in (0, -signal.SIGINT) or "error" in info:
            raise RuntimeError(f"Server failed. See {output / 'setup.json'}")
    return results


def sampling(mode):
    """Use fixed draws to compare the app's stochastic defaults across builds."""
    if mode == "greedy":
        return {"temperature": 0}
    if mode == "default":
        return {"temperature": 0.8, "seed": 2847, "top_k": 40, "top_p": 0.95, "min_p": 0.05}
    raise ValueError("Unknown sampling preset")


def request(model, messages, cap, mode, effort):
    """Leave the effort out for "template", as a client that never sets one does."""
    reasoning = {} if effort == "template" else {"reasoning_effort": effort}
    return dict(model=MODELS[model][0], messages=messages, max_tokens=cap, stream=True,
                stream_options={"include_usage": True}, **reasoning, **sampling(mode))


def requests_for(model, cases, mode, *, complete, effort=None):
    """Freeze the exact requests before starting the first side of the pair."""
    effort = effort or MODELS[model][3]
    requests = {}
    for name in ["warmup", *cases]:
        task = "mail" if name == "warmup" else name
        cap = 16 if name == "warmup" else (EFFORTS[effort] if complete else CASES[task])
        requests[name] = request(model, workload(task), cap, mode, effort)
    return requests


def tool_turns(model, mode, effort):
    """A file and a calendar lookup, each with its answer, on a 2K and a 4K system and tool prefix.

    The second lookup is a new chat on the same prefix. The two sizes differ from their
    first line and first tool, so neither can reuse the other's text.
    """
    data = json.loads((ROOT / "docs/benchmark-prompts/tool-turns-v1/cases.json").read_text())
    requests, turns = requests_for(model, [], mode, complete=True, effort=effort), {}
    for size, profile in data["profiles"].items():
        system = "\n\n".join([f"Synthetic profile {size}.", data["system"], *data["skills"][:profile["skills"]]])
        for name, case in data["cases"].items():
            messages = [dict(role="system", content=system), dict(role="user", content=case["user"])]
            body = dict(request(model, messages, EFFORTS[effort], mode, effort), tools=data["tools"][-profile["tools"]:])
            requests[f"{size}-{name}-call"] = requests[f"{size}-{name}-answer"] = body
            turns[f"{size}-{name}-call"] = dict(call=case["call"])
            turns[f"{size}-{name}-answer"] = dict(result=case["result"], answer=case["answer"])
    return requests, turns


def follow_up(body, row, reasoning, result):
    """Replay the model's own turn as the app does, then the scripted tool result.

    Arguments keep the order they arrived in. Only the call ID changes. The server
    draws it at random and a template may print it, so both sides use a fixed one.
    """
    call = row["tool_calls"][0]
    function = dict(name=call["name"], arguments=json.dumps(call["arguments"]))
    return dict(body, messages=[
        *body["messages"],
        dict(role="assistant", content=row["content"], reasoning_content=reasoning,
             tool_calls=[dict(id="call_1", type="function", function=function)]),
        dict(role="tool", tool_call_id="call_1", content=result)])


def without_reasoning(body):
    """The request as saved on disk. Replayed reasoning is reduced to its digest."""
    messages = []
    for message in body["messages"]:
        if message.get("reasoning_content"):
            digest = hashlib.sha256(message["reasoning_content"].encode("utf-8")).hexdigest()
            message = dict(message, reasoning_content="sha256:" + digest)
        messages.append(message)
    return dict(body, messages=messages)


def mini_boundaries():
    """Exercise changes in expert and attention dispatch on a fixed CSV task."""
    intro, table = workload("files")[0]["content"].split("File: work-orders.csv\n")
    header, *rows = table.splitlines()
    selected = ("SV-4276", "SV-4731", "SV-5165")
    keep = [next(r for r in rows if r.startswith(key + ",")) for key in selected]
    other = [r for r in rows if r not in keep]
    requests = {}
    # Whole CSV rows, measured unpadded prompt length, target lengths.
    # Check the lengths reported by the server, including special tokens.
    for size, base, lengths in [
        (18, 463, [463, 513, 514]),
        (46, 974, [974, 1024, 1025, 1026, 1027, 1029, 1030, 1032, 1033, 1040, 1041, 1043, 1044, 1055, 1056]),
        (74, 1495, [1495, 1537, 1538]),
    ]:
        records = other[:size - len(keep)]
        for i, row in zip((1, size // 2, size - 1), keep):
            records.insert(i, row)
        if len(records) != size:
            raise ValueError("Incomplete work orders fixture")
        prompt = intro + "File: work-orders.csv\n" + "\n".join([header, *records]) + "\n"
        for n in lengths:
            content = "Divider (ignore):" + " x" * (n - base) + "\n\n" + prompt
            requests[str(n)] = dict(model=MODELS["mini"][0], messages=[dict(role="user", content=content)],
                                    max_tokens=384, stream=True, stream_options={"include_usage": True},
                                    reasoning_effort="none", **sampling("greedy"))
    return requests


def boundary_differences(a, b):
    requests = mini_boundaries()
    for side in (a, b):
        if side.keys() != requests.keys():
            raise ValueError("Missing boundary case or unexpected result")
        for name, row in side.items():
            check_sample(row, complete=True)
            if (row["prompt_tokens"] != int(name) or row["reasoning_chars"] or
                    row["completion_tokens"] >= requests[name]["max_tokens"]):
                raise ValueError(f"Unexpected token count at {name}")
    return [name for name in requests if not same_work(a[name], b[name])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", required=True, type=Path, help="Directory containing the control release server and bundles")
    p.add_argument("--candidate", required=True, type=Path, help="Directory containing the candidate release server and bundles")
    p.add_argument("--library", type=Path, default=Path.home() / "llm-models/gguf")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--app-gguf", action="store_true",
                   help="Use the Mac app’s adaptive GGUF memory settings on both builds (always on for Swift-Qwen4)")
    p.add_argument("--sampling", choices=("greedy", "default"), default="greedy",
                   help="Use greedy decoding or the app's default sampler with a fixed seed")
    p.add_argument("--reasoning-effort", choices=EFFORTS,
                   help="Use template to send no effort and measure the model's own default "
                        "(default none, except low for muse and template for pico)")
    p.add_argument("--complete", action="store_true",
                   help="Give each answer up to 2048 tokens (4096 with the template effort) and require a natural stop")
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--mini-boundaries", action="store_true",
                   help="Check MiniCPM5 parity on 21 lengths, without reporting speed ratios")
    p.add_argument("--tool-turns", choices=("fresh", "cached"),
                   help="Check synthetic file and calendar lookups on 2K and 4K tool prompts instead of the tasks, "
                        "with prompt reuse off or on")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.rounds < 1 or len(set(args.cases)) != len(args.cases):
        p.error("Expected positive rounds and distinct cases")
    if args.control.resolve() == args.candidate.resolve():
        p.error("Use two different release directories")
    default = MODELS[args.model][3]
    effort = args.reasoning_effort or default
    if effort == "none" and default != "none":
        p.error(f"{args.model} cannot turn reasoning off. Omit --reasoning-effort to use {default}")
    args.reasoning_effort, args.turns = effort, {}
    args.prompt_cache = "single-prefix" if args.tool_turns == "cached" else "off"
    if args.mini_boundaries:
        if (args.model != "mini" or not args.app_gguf or args.sampling != "greedy" or not args.complete
                or args.rounds != 1 or args.cases != list(CASES) or effort != "none" or args.tool_turns):
            p.error("Boundary checks require --model mini --app-gguf --complete --rounds 1 and greedy sampling, "
                    "without reasoning or --tool-turns")
        args.requests = mini_boundaries()
        args.cases = list(args.requests)
    elif args.tool_turns:
        if args.cases != list(CASES):
            p.error("--tool-turns runs its own requests. Omit --cases")
        args.requests, args.turns = tool_turns(args.model, args.sampling, effort)
        args.cases, args.complete = list(args.turns), True
    else:
        if effort != "none" and not args.complete:
            p.error("Reasoning can use up the short limits before any visible text. Add --complete")
        args.requests = requests_for(args.model, args.cases, args.sampling, complete=args.complete, effort=effort)
    args.out.mkdir(parents=True, exist_ok=False)
    provenance = dict(command=[sys.executable, "-B", *sys.argv], script_sha256=sha(Path(__file__)),
                      context_args=gguf_options(args.model, args.app_gguf)[0],
                      tasks=args.cases, rounds=args.rounds, complete=args.complete, sampling=sampling(args.sampling),
                      reasoning_effort=effort, prompt_cache=args.prompt_cache)
    if (ROOT / ".git").exists():
        provenance.update(checkout=cmd("git", "-C", str(ROOT), "rev-parse", "HEAD"),
                          changed=cmd("git", "-C", str(ROOT), "status", "--short", "--", "Sources", "Package.swift"))
    write(args.out / "invocation.json", provenance)
    # run() already scored each call and answer in a tool turn.
    check = partial(check_counts, reuse=args.prompt_cache != "off") if args.tool_turns else check_sample
    pair, rows, builds = {}, [], {}
    for r, side in schedule(args.rounds):
        pair[side] = run(side, args.out / f"{r}-{side}", args, builds)
        if len(pair) == 2:
            if args.mini_boundaries:
                differences = boundary_differences(pair["control"], pair["candidate"])
                write(args.out / "boundaries.json", dict(lengths=args.cases, differences=differences))
                if differences:
                    raise SystemExit("Different replies at " + ", ".join(differences))
                print("All 21 MiniCPM5 replies match. This run measures parity only.")
                return
            result = compare(pair, hidden=effort != "none", check=check)
            if args.tool_turns:
                # A diagnostic. Its turns never count towards workload totals.
                result = {k: result[k] for k in ("exact", "by_case")}
            rows.append(result)
            pair.clear()
            write(args.out / "pairs.json", rows)
            print("round", r, {k: v for k, v in rows[-1].items() if k != "by_case"}, flush=True)
    if not all(row["exact"] for row in rows):
        changed = {name: case["differs"] for row in rows for name, case in row["by_case"].items() if case["differs"]}
        raise SystemExit(f"Outputs or token reuse differed. No aggregate speed claim. {changed}")
    report = summarize(rows)
    if args.tool_turns:
        write(args.out / "tool-turns.json", dict(mode=args.tool_turns, rounds=args.rounds, turns=report["by_case"]))
        print("Median seconds as control, candidate and paired ratio")
        for name, turn in report["by_case"].items():
            print(name, turn["prompt_tokens"], f"prompt, {turn['cached_tokens']} cached", {
                phase: [round(turn[phase][k], 3) for k in ("control", "candidate", "median_ratio")]
                for phase in ("visible", "wall")})
        return
    write(args.out / "report.json", report)
    summary = {phase: report[phase]["median_ratio"] for phase in PHASES}
    write(args.out / "median.json", summary)
    print("Median paired ratios", summary)


if __name__ == "__main__":
    main()
