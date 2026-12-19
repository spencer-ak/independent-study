#!/usr/bin/env python3
"""Run and summarize the fixed, locally served 20-case BFCL quantization pilot."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-1.7B"
REGISTRY = MODEL + "-FC"
CATEGORIES = {"simple_python": 10, "parallel": 5, "irrelevance": 5}
MODEL_FILES = {"fp16": "Qwen3-1.7B-f16.gguf", "q4": "Qwen3-1.7B-Q4_K_M.gguf"}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def request_json(url, body=None, timeout=5):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def environment():
    env = os.environ.copy()
    env.update({
        "BFCL_PROJECT_ROOT": str(ROOT),
        "LOCAL_SERVER_ENDPOINT": "127.0.0.1",
        "LOCAL_SERVER_PORT": "1053",
        "REMOTE_OPENAI_BASE_URL": "http://127.0.0.1:1053/v1",
        "REMOTE_OPENAI_API_KEY": "EMPTY",
        "REMOTE_OPENAI_TOKENIZER_PATH": str(ROOT / "tokenizer"),
        "TOKENIZERS_PARALLELISM": "false",
    })
    return env


def checked_command(command, log_path, env, timeout):
    print("RUN", " ".join(map(str, command)), flush=True)
    start = time.monotonic()
    with log_path.open("w") as log:
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, timeout=timeout)
    elapsed = time.monotonic() - start
    if completed.returncode:
        raise RuntimeError(f"Command exited {completed.returncode}; see {log_path}")
    return {"command": list(map(str, command)), "elapsed_seconds": elapsed, "returncode": 0}


def sample_memory(pid, stop, samples, errors, start):
    while not stop.is_set():
        try:
            value = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)],
                                            text=True, stderr=subprocess.DEVNULL, timeout=3).strip()
            if value:
                samples.append({"elapsed_seconds": time.monotonic() - start,
                                "rss_bytes": int(value) * 1024})
        except (subprocess.SubprocessError, ValueError) as exc:
            if not stop.is_set():
                errors.append(str(exc))
        stop.wait(0.5)


def stop_server(server):
    if server.poll() is None:
        os.killpg(server.pid, signal.SIGINT)
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait(timeout=10)


def run_variant(variant, server_binary, output_root, timeout):
    folder = output_root / variant
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "run.json").exists() or (folder / "result").exists():
        raise RuntimeError(f"Refusing to reuse existing results: {folder}; choose a fresh --output-root")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", 1053)) == 0:
            raise RuntimeError("Port 1053 is already occupied; no existing service will be stopped")
    model_path = ROOT / "models" / MODEL_FILES[variant]
    command = [server_binary, "--model", str(model_path), "--alias", MODEL,
               "--host", "127.0.0.1", "--port", "1053", "--ctx-size", "8192",
               "--parallel", "1", "--gpu-layers", "99", "--seed", "1",
               "--no-cache-prompt", "--log-file", str(folder / "server.log")]
    env = environment()
    run = {"variant": variant, "server_command": command, "status": "started",
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "memory_measurement": {"method": "ps RSS sampled every 0.5 seconds",
                                  "scope": "server process; load, warmup, and generation",
                                  "not_gpu_vram": True}}
    save_json(folder / "run.json", run)
    samples, errors = [], []
    stop = threading.Event()
    started = time.monotonic()
    with (folder / "server.console.log").open("w") as console:
        print(f"Starting {variant} server", flush=True)
        server = subprocess.Popen(command, cwd=ROOT, env=env, stdout=console,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        sampler = threading.Thread(target=sample_memory,
                                   args=(server.pid, stop, samples, errors, started), daemon=True)
        sampler.start()
        try:
            deadline = time.monotonic() + 180
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited before readiness; see {folder / 'server.console.log'}")
                try:
                    health = request_json("http://127.0.0.1:1053/health")
                    if health.get("status") == "ok":
                        run["health"] = health
                        break
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("Server did not become healthy within 180 seconds")
                time.sleep(0.5)
            warmup = {"model": MODEL, "prompt": "<|im_start|>user\nReply with the word OK.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                      "temperature": 0, "max_tokens": 16}
            save_json(folder / "warmup.json", {"request": warmup,
                      "response": request_json("http://127.0.0.1:1053/v1/completions", warmup, timeout=120)})
            generate = [str(ROOT / ".venv/bin/bfcl"), "generate", "--model", REGISTRY,
                        "--run-ids", "--skip-server-setup", "--num-threads", "1",
                        "--temperature", "0", "--include-input-log", "--result-dir", str(folder / "result")]
            run["generate"] = checked_command(generate, folder / "generate.log", env, timeout)
        except BaseException as exc:
            run["status"] = "failed"
            run["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            stop.set()
            sampler.join(timeout=5)
            stop_server(server)
            run["server_returncode_after_shutdown"] = server.returncode
            run["memory_measurement"].update({
                "samples": len(samples), "sampling_errors": errors,
                "max_sampled_rss_bytes": max((s["rss_bytes"] for s in samples), default=None)})
            with (folder / "memory-samples.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["elapsed_seconds", "rss_bytes"])
                writer.writeheader()
                writer.writerows(samples)
            save_json(folder / "run.json", run)
    evaluate = [str(ROOT / ".venv/bin/bfcl"), "evaluate", "--model", REGISTRY,
                "--test-category", ",".join(CATEGORIES), "--partial-eval",
                "--result-dir", str(folder / "result"), "--score-dir", str(folder / "score")]
    try:
        run["evaluate"] = checked_command(evaluate, folder / "evaluate.log", env, timeout)
        run["status"] = "completed"
    except BaseException as exc:
        run["status"] = "failed"
        run["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_json(folder / "run.json", run)
    print(f"Completed {variant}", flush=True)


def analyze(output_root):
    selection = json.loads((ROOT / "test_case_ids_to_generate.json").read_text())
    canonical = {category: [f"{category}_{i}" for i in range(count)]
                 for category, count in CATEGORIES.items()}
    if selection != canonical:
        raise ValueError("Selected IDs differ from the fixed 20-case protocol")
    summary = {"schema_version": 1, "hardware": json.loads((ROOT / "hardware.json").read_text()),
               "protocol": {"model": MODEL, "registry": REGISTRY, "case_ids": selection,
                            "benchmark_commit": "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8",
                            "thinking": False, "temperature": 0, "context_tokens": 8192,
                            "concurrency": 1, "order": ["fp16", "q4"],
                            "timing_repeats": 1, "warmup_requests_per_variant": 1,
                            "official_checker_modified": False}, "variants": {}}
    case_map = {case_id: {"id": case_id, "category": category, "variants": {}}
                for category, ids in selection.items() for case_id in ids}
    for variant in MODEL_FILES:
        folder = output_root / variant
        run = json.loads((folder / "run.json").read_text())
        if run["status"] != "completed":
            raise ValueError(f"Run {variant} was not completed")
        category_scores, all_rows = {}, []
        for category, ids in selection.items():
            relative = Path(REGISTRY.replace("/", "_")) / "non_live"
            rows = json_lines(folder / "result" / relative / f"BFCL_v4_{category}_result.json")
            found = [row["id"] for row in rows]
            if len(found) != len(set(found)) or set(found) != set(ids):
                raise ValueError(f"Missing, duplicate, or extra IDs: {variant}/{category}")
            scores = json_lines(folder / "score" / relative / f"BFCL_v4_{category}_score.json")
            header = scores[0]
            failures = {row["id"]: row for row in scores[1:]}
            if (header["total_count"] != len(ids) or
                len(failures) != len(scores) - 1 or not set(failures).issubset(ids) or
                any(row.get("valid") is not False for row in failures.values()) or
                header["correct_count"] != len(ids) - len(failures)):
                raise ValueError(f"Official score accounting mismatch: {variant}/{category}")
            category_scores[category] = header
            for row in rows:
                for field in ["latency", "output_token_count", "input_token_count"]:
                    value = row.get(field)
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                        raise ValueError(f"Missing/invalid {field} for {variant}/{row['id']}; possible inference error")
                if not isinstance(row.get("result"), str):
                    raise ValueError(f"Invalid inference response for {variant}/{row['id']}")
                case_map[row["id"]]["variants"][variant] = {
                    "correct": row["id"] not in failures,
                    "response": row["result"], "latency_seconds": row["latency"],
                    "output_tokens": row["output_token_count"], "input_tokens": row["input_token_count"],
                    "official_failure": failures.get(row["id"]),
                    "inference_log": row.get("inference_log"),
                }
            all_rows.extend(rows)
        model_path = ROOT / "models" / MODEL_FILES[variant]
        summary["variants"][variant] = {
            "model_file": str(model_path.relative_to(ROOT)), "model_file_bytes": model_path.stat().st_size,
            "model_sha256": sha256(model_path), "correct": sum(s["correct_count"] for s in category_scores.values()),
            "total": len(all_rows), "categories": category_scores,
            "median_latency_seconds": statistics.median(row["latency"] for row in all_rows),
            "total_request_latency_seconds": sum(row["latency"] for row in all_rows),
            "total_output_tokens": sum(row["output_token_count"] for row in all_rows),
            "total_input_tokens": sum(row["input_token_count"] for row in all_rows),
            "memory_measurement": run["memory_measurement"], "server_command": run["server_command"],
            "generate_elapsed_seconds": run["generate"]["elapsed_seconds"],
            "evaluate_elapsed_seconds": run["evaluate"]["elapsed_seconds"],
        }
    paired = {"both_correct": 0, "both_incorrect": 0, "fp16_only_correct": 0, "q4_only_correct": 0}
    cases = list(case_map.values())
    for case in cases:
        a, b = (case["variants"][name]["correct"] for name in ["fp16", "q4"])
        key = "both_correct" if a and b else "both_incorrect" if not a and not b else "fp16_only_correct" if a else "q4_only_correct"
        paired[key] += 1
        case["transition"] = key
        if case["variants"]["fp16"]["input_tokens"] != case["variants"]["q4"]["input_tokens"]:
            raise ValueError(f"Input token counts changed between variants for {case['id']}")
        if case["variants"]["fp16"]["inference_log"] != case["variants"]["q4"]["inference_log"]:
            raise ValueError(f"Input prompts changed between variants for {case['id']}")
    summary["paired_outcomes"] = paired
    summary["limitations"] = [
        "Twenty public first-index cases form a nonrepresentative convenience pilot; training exposure is unknown.",
        "Non-thinking generation uses an explicitly recorded BFCL prompt adapter; the official checker is unchanged.",
        "One timing pass, FP16 first then Q4; request latency includes HTTP overhead and varies with output length.",
        "Maximum sampled process RSS is not peak GPU VRAM or total machine memory.",
        "These single-turn cases score proposed calls, not real tool execution or AI safety/scheming.",
        "Irrelevance checker rewards absence of a decoded tool call; inspect these outputs for malformed calls.",
    ]
    save_json(ROOT / "summary.json", summary)
    save_json(ROOT / "case-comparisons.json", cases)
    with (ROOT / "results.csv").open("w", newline="") as stream:
        fields = ["variant", "correct", "total", "model_file_bytes", "median_latency_seconds", "total_output_tokens", "max_sampled_rss_bytes"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for variant, metrics in summary["variants"].items():
            row = {key: metrics[key] for key in fields if key not in {"variant", "max_sampled_rss_bytes"}}
            row.update(variant=variant, max_sampled_rss_bytes=metrics["memory_measurement"]["max_sampled_rss_bytes"])
            writer.writerow(row)
    print(json.dumps({"variants": summary["variants"], "paired_outcomes": paired}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--replace-analysis", action="store_true",
                        help="Explicitly allow replacing existing summary, comparison, and CSV artifacts")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--server", default=shutil.which("llama-server"))
    parser.add_argument("--generation-timeout", type=int, default=2700)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    analysis_names = ["summary.json", "case-comparisons.json", "results.csv"]
    existing = [name for name in analysis_names if (ROOT / name).exists()]
    if existing and not args.replace_analysis:
        parser.error("Analysis artifacts already exist: " + ", ".join(existing)
                     + "; preserve them or explicitly pass --replace-analysis")
    if not args.analyze_only:
        if not args.server:
            parser.error("llama-server not found; provide --server")
        for variant in MODEL_FILES:
            run_variant(variant, args.server, output_root, args.generation_timeout)
    analyze(output_root)


if __name__ == "__main__":
    main()
