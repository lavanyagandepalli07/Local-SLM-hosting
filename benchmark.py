import asyncio
import csv
import json
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone

import aiohttp
import psutil


OLLAMA_URL = "http://localhost:11434"
CONCURRENCY_LEVELS = [1, 2, 4, 8]
REPEATS = 3
MAX_OUTPUT_TOKENS = 180
OUTPUT_CSV = "benchmark_results.csv"

# These are the exact installed tags reported by `ollama list`.
MODEL_SPECS = [
    {"model_label": "Qwen2.5 0.5B", "params_b": 0.5, "quantization": "Q4_K_M", "ollama_name": "qwen2.5:0.5b"},
    {"model_label": "Qwen2.5 0.5B", "params_b": 0.5, "quantization": "Q8_0", "ollama_name": "qwen2.5:0.5b-instruct-q8_0"},
    {"model_label": "Qwen2.5 1.5B", "params_b": 1.5, "quantization": "Q4_K_M", "ollama_name": "qwen2.5:1.5b"},
    {"model_label": "Qwen2.5 1.5B", "params_b": 1.5, "quantization": "Q8_0", "ollama_name": "qwen2.5:1.5b-instruct-q8_0"},
    {"model_label": "Qwen2.5 3B", "params_b": 3.0, "quantization": "Q4_K_M", "ollama_name": "qwen2.5:3b"},
    {"model_label": "Qwen2.5 3B", "params_b": 3.0, "quantization": "Q8_0", "ollama_name": "qwen2.5:3b-instruct-q8_0"},
]

# Same prompt for every run. Confirm prompt_tokens in the CSV is about 100-150.
PROMPT = """You are helping a student understand how small language models behave on
ordinary computers. Explain how a local language model receives a prompt,
processes it, and generates a response. Describe the roles of the CPU, GPU,
system memory, model weights, and context or KV cache in plain language.
Then give a realistic example of what might happen to response time when
several people send requests at once. Use a short numbered list, define any
technical term the first time you use it, and finish with two practical tips
for measuring performance fairly. Make the explanation complete enough for a
beginner, but avoid repeating the same point."""

FIELDS = [
    "run_id", "timestamp_utc", "model_label", "params_b", "quantization",
    "ollama_name", "concurrency", "repeat", "request_number", "prompt_tokens",
    "output_tokens", "ttft_ms", "user_tps", "request_duration_s",
    "batch_duration_s", "batch_total_tps", "peak_system_ram_mb",
    "peak_cpu_percent", "gpu_monitor", "peak_gpu_vram_mb",
    "peak_gpu_util_percent", "error",
]


def gpu_stats():
    if not shutil.which("nvidia-smi"):
        return None, None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=True,
        )
        memory_mb, utilization = result.stdout.strip().splitlines()[0].split(",")
        return float(memory_mb.strip()), float(utilization.strip())
    except Exception:
        return None, None


async def sample_resources(stop, samples):
    while not stop.is_set():
        gpu_mem, gpu_util = await asyncio.to_thread(gpu_stats)
        samples.append({
            "ram": psutil.virtual_memory().used / (1024 * 1024),
            "cpu": psutil.cpu_percent(interval=None),
            "gpu_mem": gpu_mem,
            "gpu_util": gpu_util,
        })
        await asyncio.sleep(0.2)


async def warm_model(session, name):
    payload = {
        "model": name,
        "messages": [{"role": "user", "content": "Reply with ready."}],
        "stream": False,
        "keep_alive": "10m",
        "options": {"num_predict": 1},
    }
    async with session.post(f"{OLLAMA_URL}/api/chat", json=payload) as response:
        response.raise_for_status()
        await response.json()


async def one_request(session, spec, request_number):
    payload = {
        "model": spec["ollama_name"],
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": True,
        "keep_alive": "10m",
        "options": {"num_predict": MAX_OUTPUT_TOKENS},
    }
    start = time.perf_counter()
    first_content = None
    final = {}
    try:
        async with session.post(f"{OLLAMA_URL}/api/chat", json=payload) as response:
            response.raise_for_status()
            async for raw_line in response.content:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                if chunk.get("message", {}).get("content") and first_content is None:
                    first_content = time.perf_counter()
                if chunk.get("done"):
                    final = chunk
        end = time.perf_counter()
        tokens = final.get("eval_count")
        eval_ns = final.get("eval_duration")
        tps = tokens / (eval_ns / 1_000_000_000) if tokens is not None and eval_ns else None
        return {
            "request_number": request_number,
            "prompt_tokens": final.get("prompt_eval_count"),
            "output_tokens": tokens,
            "ttft_ms": (first_content - start) * 1000 if first_content else None,
            "user_tps": tps,
            "duration": end - start,
            "error": "",
        }
    except Exception as exc:
        return {
            "request_number": request_number, "prompt_tokens": None,
            "output_tokens": None, "ttft_ms": None, "user_tps": None,
            "duration": time.perf_counter() - start, "error": str(exc),
        }


def peak(samples, field):
    values = [item[field] for item in samples if item[field] is not None]
    return max(values) if values else ""


async def main():
    timeout = aiohttp.ClientTimeout(total=900)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        async with session.get(f"{OLLAMA_URL}/api/tags") as response:
            response.raise_for_status()
            installed = await response.json()

        names = {item.get("name") or item.get("model") for item in installed.get("models", [])}
        missing = [item["ollama_name"] for item in MODEL_SPECS if item["ollama_name"] not in names]
        if missing:
            raise RuntimeError("Ollama is missing these tags: " + ", ".join(missing))

        has_nvidia_monitor = shutil.which("nvidia-smi") is not None
        if has_nvidia_monitor:
            print("NVIDIA GPU monitor found; recording GPU memory and utilization.")
        else:
            print("No NVIDIA GPU monitor found; GPU fields will say N/A. CPU and system RAM will still be recorded.")

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if os.path.exists(OUTPUT_CSV):
            backup = f"benchmark_results_before_{run_id}.csv"
            shutil.copy2(OUTPUT_CSV, backup)
            print(f"Backed up existing CSV to {backup}")

        with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()

            for spec in MODEL_SPECS:
                print(f"Loading {spec['ollama_name']}...")
                await warm_model(session, spec["ollama_name"])

                for concurrency in CONCURRENCY_LEVELS:
                    for repeat in range(1, REPEATS + 1):
                        print(f"{spec['model_label']} {spec['quantization']}: users={concurrency}, repeat={repeat}")
                        samples = []
                        stop = asyncio.Event()
                        monitor = asyncio.create_task(sample_resources(stop, samples))
                        batch_start = time.perf_counter()
                        results = await asyncio.gather(*[
                            one_request(session, spec, number)
                            for number in range(1, concurrency + 1)
                        ])
                        batch_duration = time.perf_counter() - batch_start
                        stop.set()
                        await monitor

                        valid_tokens = [r["output_tokens"] for r in results if r["output_tokens"] is not None]
                        batch_tps = sum(valid_tokens) / batch_duration if valid_tokens and batch_duration else ""
                        common = {
                            "run_id": run_id,
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "model_label": spec["model_label"],
                            "params_b": spec["params_b"],
                            "quantization": spec["quantization"],
                            "ollama_name": spec["ollama_name"],
                            "concurrency": concurrency,
                            "repeat": repeat,
                            "batch_duration_s": round(batch_duration, 3),
                            "batch_total_tps": round(batch_tps, 3) if batch_tps != "" else "",
                            "peak_system_ram_mb": round(peak(samples, "ram") or 0, 2),
                            "peak_cpu_percent": round(peak(samples, "cpu") or 0, 2),
                            "gpu_monitor": "nvidia-smi available" if has_nvidia_monitor else "N/A - no NVIDIA GPU",
                            "peak_gpu_vram_mb": peak(samples, "gpu_mem") if has_nvidia_monitor else "N/A",
                            "peak_gpu_util_percent": peak(samples, "gpu_util") if has_nvidia_monitor else "N/A",
                        }
                        for result in results:
                            writer.writerow({
                                **common,
                                "request_number": result["request_number"],
                                "prompt_tokens": result["prompt_tokens"] or "",
                                "output_tokens": result["output_tokens"] or "",
                                "ttft_ms": round(result["ttft_ms"], 2) if result["ttft_ms"] is not None else "",
                                "user_tps": round(result["user_tps"], 3) if result["user_tps"] is not None else "",
                                "request_duration_s": round(result["duration"], 3),
                                "error": result["error"],
                            })
                        file.flush()

    print(f"Done. Results are in {OUTPUT_CSV}")
    print(f"Hardware: {platform.platform()} | {platform.processor()} | {psutil.virtual_memory().total / (1024 ** 3):.1f} GB RAM")


if __name__ == "__main__":
    asyncio.run(main())
