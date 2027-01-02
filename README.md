# Local SLM Hosting and Inference Benchmark

This project measures local inference latency, throughput, and system resource use for Qwen2.5 models served by Ollama. It compares three model sizes at two quantization levels under concurrent requests.

## Setup used

- OS: Windows 10 Home Single Language
- CPU: Intel Core Ultra 7 155H
- System RAM: 16 GB installed
- GPU: Integrated Intel graphics; no NVIDIA GPU was available to the benchmark's GPU monitor
- Ollama: 0.40.16
- Model family and sizes: Qwen2.5 0.5B, 1.5B, and 3B
- Quantizations: Q4_K_M and Q8_0

## What was done

1. Installed the three Qwen2.5 sizes in Q4_K_M and Q8_0 using Ollama model tags. The Q4 tags are `qwen2.5:0.5b`, `qwen2.5:1.5b`, and `qwen2.5:3b`; the Q8 tags end in `-instruct-q8_0`.
2. Sent the same prompt to each model at concurrency levels 1, 2, 4, and 8, with three repeats per combination.
3. Recorded time to first token (TTFT), output token count, per-user tokens per second, batch total throughput, system RAM use, and CPU use.
4. Created plots for TTFT versus concurrency and memory/throughput versus model size.
5. Ran four qualitative prompts (arithmetic, instruction following, code, and factual recall) against all six model variants and saved the responses.
6. Summarized hardware, measured behavior, and quality observations in `findings.md`.

## Run it again

Start Ollama and confirm the configured model tags are installed:

```powershell
ollama list
```

Install the Python packages used by the scripts if they are missing:

```powershell
python -m pip install aiohttp psutil pandas matplotlib
```

From this project folder, run:

```powershell
python benchmark.py
python plot.py
python spot_check.py
```

`benchmark.py` tests six model/quantization variants, four concurrency levels, and three repeats (270 requests total). It backs up an existing `benchmark_results.csv` before writing a new run. `plot.py` reads that CSV. `spot_check.py` saves 24 responses to `spot_check_results.json` with an output limit of 350 tokens.

## Files

- `benchmark.py` — asynchronous Ollama streaming benchmark.
- `benchmark_results.csv` — raw request-level measurements. Batch-level values repeat on each request row in that batch; don't sum repeated batch throughput values.
- `plot.py` — generates the two plots below.
- `plot_ttft_vs_concurrency.png` — median TTFT by concurrency and model/quantization.
- `plot_memory_vs_model_size.png` — system RAM use and batch throughput at eight users by model size.
- `spot_check.py` — runs the qualitative prompt set across the matched Q4_K_M and Q8_0 variants.
- `spot_check_results.json` — saved prompt/answer pairs for manual quality review.
- `findings.md` — hardware details, interpretation, and spot-check observations.

## Results summary

The completed benchmark contains 270 rows with no recorded request errors. At eight users, median TTFT increased with model size: about 9.85 seconds for 0.5B Q4_K_M, 22.66 seconds for 1.5B, and 43.29 seconds for 3B. Q8_0 was slower in those runs at about 10.19, 26.31, and 52.13 seconds respectively.

Total batch throughput stayed nearly flat from one to eight concurrent users. Q4_K_M did not double speed compared with Q8_0; its measured advantage at eight users ranged from roughly 3% to 20% across these model sizes. The main observed effect of concurrency was much higher response latency without a comparable throughput gain.

The spot check has 24 saved responses with no request errors. It found some small-model mistakes in the code and instruction-following prompts; see `findings.md` for examples.

## Measurement limits

- The benchmark prompt measured 158 tokens, slightly above the assignment's suggested 100–150 tokens. Generated output was capped at 180 tokens.
- RAM is system-wide memory in use, not a model-only measurement, so it cannot establish exact memory savings per quantization.
- GPU metrics are collected only when `nvidia-smi` is available. The tested machine has integrated Intel graphics, whose GPU utilization and shared graphics memory were not measured.
- The results show a concurrency-related latency/throughput ceiling, but they do not distinguish CPU compute limits from memory bandwidth or queueing effects.
