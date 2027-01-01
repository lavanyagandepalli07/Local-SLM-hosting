import asyncio
import aiohttp
import time
import pandas as pd
import psutil
import os
import json

# --- CONFIGURATION ---
# IMPORTANT: Make sure these match your 'ollama list' output exactly!
MODELS = ["qwen2.5:0.5b", "qwen2.5:3b"]
CONCURRENCY_LEVELS = [1, 2, 4, 8]
PROMPT = "Write a short story about a robot learning to paint."
MAX_TOKENS = 150
# ---------------------


async def fetch_completion(session, model, concurrency_idx, results_list):
    url = "http://localhost:11434/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "stream": True
    }

    print(f"    [Request] Sending request for {model} (Concurrency {concurrency_idx})")
    start_time = time.perf_counter()
    ttft = None
    tokens_received = 0
    first_token_time = None
    try:
        async with session.post(url, json=payload) as response:
            if response.status != 200:
                print(f"    [Error] Received status {response.status} for {model}")
                return

            async for line in response.content:
                if line:
                    line_str = line.decode('utf-8').strip()
                    if line_str.startswith('data: '):
                        line_str = line_str[6:]
                    if line_str == '[DONE]':
                        break
                    
                    try:
                        data = json.loads(line_str)
                        delta = data.get('choices', [{}])[0].get('delta', {})
                        content = delta.get('content', '')
                        
                        if content:
                            tokens_received += 1
                            if ttft is None:
                                ttft = (time.perf_counter() - start_time) * 1000  # ms
                                first_token_time = time.perf_counter()
                    except json.JSONDecodeError:
                        continue

        end_time = time.perf_counter()
        total_time = end_time - start_time

        if first_token_time and tokens_received > 1:
            tps = (tokens_received - 1) / (end_time - first_token_time)
        else:
            tps = 0

        result_entry = {
            "Model": model,
            "Concurrency": concurrency_idx,
            "TTFT (ms)": round(ttft, 2) if ttft else 0,
            "TPS / User": round(tps, 2),
            "Total_Tokens": tokens_received,
            "Duration (s)": round(total_time, 2)
        }
        results_list.append(result_entry)
        print(f"    [Success] Finished {model} at {concurrency_idx}. TTFT: {result_entry['TTFT (ms)']}ms, TPS: {result_entry['TPS / User']}")
    except Exception as e:
        print(f"    [CRITICAL ERROR] with {model} at concurrency {concurrency_idx}: {e}")


async def run_benchmark():
    print("--- Starting Debug Benchmark ---")
    print(f"Models to test: {MODELS}")
    results = []

    # Check if Ollama is reachable before starting
    async with aiohttp.ClientSession() as session:
        async with session.get("http://localhost:11434/api/tags") as resp:
            if resp.status != 200:
                print("!!! ERROR: Could not connect to Ollama at http://localhost:11434")
                print("Make sure the Ollama app is running.")
                return

        for model in MODELS:
            print(f"\n>>> Benchmarking Model: {model}")
            for n in CONCURRENCY_LEVELS:
                print(f"  Testing Concurrency: {n}")
                tasks = []
                for i in range(n):
                    tasks.append(fetch_completion(session, model, n, results))

                process = psutil.Process(os.getpid())
                mem_before = process.memory_info().rss / (1024 * 1024)

                await asyncio.gather(*tasks)

                mem_after = process.memory_info().rss / (1024 * 1024)
                peak_mem = max(mem_before, mem_after)

                for result in results:
                    if result["Model"] == model and result["Concurrency"] == n:
                        result["Peak_RAM_MB"] = round(peak_mem, 2)

    if not results:
        print("\n!!! ERROR: No results were collected. Check the print logs above.")
    else:
        df = pd.DataFrame(results)
        if "Peak_RAM_MB" not in df.columns:
            df["Peak_RAM_MB"] = 0

        df.to_csv("benchmark_results.csv", index=False)
        print("\n--- Benchmark Complete! ---")
        print("Results saved to benchmark_results.csv")
        print(df)


if __name__ == "__main__":
    asyncio.run(run_benchmark())