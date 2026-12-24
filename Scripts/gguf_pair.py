#!/usr/bin/env python3
"""Compare two local MferenceServer release directories on the same GGUF.

Run one loopback server at a time. A fresh prompt must have zero cached tokens.
No model installation, app launch, tool calls, remote scoring or updates.
"""
import argparse
import ctypes
import datetime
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
MODELS = {
    "gemma": ("gemma4-12b-mference-v2-r4-q4_k_m", ["gemmaR4"], 16),
    "mini": ("minicpm5-15b-a2.5b-q4_k_m", ["miniCPM15"], 16),
    "swift": ("swift-qwen4-35b-a3b-iq2_s", ["swiftQwen4", "swiftQwen4Table"], 32),
}
WATCH = (r"MferenceServer|MferenceCLI|MferencePackageTests|swiftpm-testing-helper|mlx_lm|mlx-lm|"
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
    for name, size, expected in files:
        path = library / name
        if path.stat().st_size != size or sha(path) != expected:
            raise RuntimeError(f"File length or digest mismatch for {name}")
    return files


def check_sample(row, *, complete=False):
    if complete and row["finish_reason"] == "length":
        raise ValueError("Answer truncated at the output limit")
    t = row["server_timings"]
    if (not t or t["cache_n"] != 0 or row["cached_tokens"] != 0 or
            t["prompt_n"] != row["prompt_tokens"] or t["prompt_n"] <= 0 or
            t["predicted_n"] != row["completion_tokens"] or t["predicted_n"] < 2 or
            not row["content"].strip() or row["finish_reason"] not in ("stop", "length") or
            not all(math.isfinite(x) and x > 0 for x in
                    (t["prompt_ms"], t["predicted_ms"], row["ttft_s"], row["total_s"]))):
        raise ValueError("Expected fresh prompt, complete answer and finite positive timings")


def same_work(a, b):
    keys = ("content", "finish_reason", "completion_tokens", "prompt_tokens", "reasoning_chars")
    return all(a[key] == b[key] for key in keys) and a["reasoning_chars"] == 0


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


def compare(pair):
    a, b = pair["control"], pair["candidate"]
    if not a or a.keys() != b.keys():
        raise ValueError("Missing trial or unmatched workload")
    totals = {key: [0, 0] for key in ("prefill", "decode", "ttft", "wall")}
    cases = {}
    for name in a:
        for row in (a[name], b[name]):
            check_sample(row)
        exact = same_work(a[name], b[name])
        row = a[name]
        cases[name] = {
            "exact": exact, "timings": {},
            "content_sha256": hashlib.sha256(row["content"].encode("utf-8")).hexdigest(),
            **{k: row[k] for k in ("finish_reason", "prompt_tokens", "completion_tokens")},
        }
        for phase, times in totals.items():
            values = []
            for i, row in enumerate((a[name], b[name])):
                if phase in ("prefill", "decode"):
                    key = "prompt_ms" if phase == "prefill" else "predicted_ms"
                    value = row["server_timings"][key]
                else:
                    value = row["ttft_s" if phase == "ttft" else "total_s"]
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
    keys = ("finish_reason", "prompt_tokens", "completion_tokens", "content_sha256")
    if any(p["by_case"].keys() != first.keys() or
           any(p["by_case"][name][k] != first[name][k] for name in first for k in keys)
           for p in pairs):
        raise ValueError("Workloads or answers changed across rounds")

    def stats(names):
        result = {}
        for phase, count in (("prefill", "prompt_tokens"), ("decode", "completion_tokens"),
                             ("ttft", None), ("wall", None)):
            times = [[sum(p["by_case"][name]["timings"][phase][i] for name in names)
                      for i in (0, 1)] for p in pairs]
            ratios = [a / b for a, b in times]
            item = dict(median_ratio=statistics.median(ratios), min_ratio=min(ratios),
                        max_ratio=max(ratios), unit="tokens/s" if count else "s")
            for i, side in enumerate(("control", "candidate")):
                tokens = sum(first[name][count] for name in names) if count else None
                item[side] = statistics.median(tokens * 1000 / t[i] if count else t[i] for t in times)
            result[phase] = item
        return result

    return dict(rounds=len(pairs), **stats(first), by_case={
        name: {**{k: first[name][k] for k in keys}, **stats([name])} for name in first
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
            *context_args, "--prompt-cache-mode", "off"]
    info["argv"] = argv
    write(output / "setup.json", info)
    results = {}
    with (output / "server.log").open("w") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            swap_mb = info["swap_baseline_mb"]
            wait_ready(proc, port, model_id, advertised)
            for name, body in args.requests.items():
                before = conditions(proc.pid, swap_mb)
                write(output / (name + "-request.json"), body)
                row = stream_completion("127.0.0.1", port, body, 360)
                row.update(before=before, after=conditions(proc.pid, swap_mb), memory=footprint(proc.pid))
                write(output / (name + ".json"), row)
                check_sample(row, complete=args.complete and name != "warmup")
                t = row["server_timings"]
                print(output.name, name, row["finish_reason"], t["prompt_n"], t["predicted_n"],
                      "%.2f pp/s %.2f tg/s %.3f s to text %.3f s wall" %
                      (t["prompt_per_second"], t["predicted_per_second"], row["ttft_s"], row["total_s"]), flush=True)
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


def requests_for(model, cases, mode, *, complete):
    """Freeze the exact requests before starting the first side of the pair."""
    requests = {}
    for name in ["warmup", *cases]:
        task = "mail" if name == "warmup" else name
        cap = 16 if name == "warmup" else (2048 if complete else CASES[task])
        requests[name] = dict(model=MODELS[model][0], messages=workload(task), max_tokens=cap,
                              stream=True, stream_options={"include_usage": True}, reasoning_effort="none",
                              **sampling(mode))
    return requests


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
    p.add_argument("--complete", action="store_true",
                   help="Give each answer up to 2048 tokens and require a natural stop")
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--mini-boundaries", action="store_true",
                   help="Check MiniCPM5 parity on 21 lengths, without reporting speed ratios")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.rounds < 1 or len(set(args.cases)) != len(args.cases):
        p.error("Expected positive rounds and distinct cases")
    if args.control.resolve() == args.candidate.resolve():
        p.error("Use two different release directories")
    if args.mini_boundaries:
        if (args.model != "mini" or not args.app_gguf or args.sampling != "greedy" or not args.complete
                or args.rounds != 1 or args.cases != list(CASES)):
            p.error("Boundary checks require --model mini --app-gguf --complete --rounds 1 and greedy sampling")
        args.requests = mini_boundaries()
        args.cases = list(args.requests)
    else:
        args.requests = requests_for(args.model, args.cases, args.sampling, complete=args.complete)
    args.out.mkdir(parents=True, exist_ok=False)
    provenance = dict(command=[sys.executable, "-B", *sys.argv], script_sha256=sha(Path(__file__)),
                      context_args=gguf_options(args.model, args.app_gguf)[0],
                      tasks=args.cases, rounds=args.rounds, complete=args.complete, sampling=sampling(args.sampling))
    if (ROOT / ".git").exists():
        provenance.update(checkout=cmd("git", "-C", str(ROOT), "rev-parse", "HEAD"),
                          changed=cmd("git", "-C", str(ROOT), "status", "--short", "--", "Sources", "Package.swift"))
    write(args.out / "invocation.json", provenance)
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
            rows.append(compare(pair))
            pair.clear()
            write(args.out / "pairs.json", rows)
            print("round", r, {k: v for k, v in rows[-1].items() if k != "by_case"}, flush=True)
    if not all(row["exact"] for row in rows):
        raise SystemExit("Outputs differed. No aggregate speed claim.")
    report = summarize(rows)
    write(args.out / "report.json", report)
    summary = {phase: report[phase]["median_ratio"] for phase in ("prefill", "decode", "ttft", "wall")}
    write(args.out / "median.json", summary)
    print("Median paired ratios", summary)


if __name__ == "__main__":
    main()
