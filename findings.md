# Local SLM Hosting and Inference Findings

## Hardware and setup
- OS: Windows 10 Home Single Language, version 2009
- CPU: Intel Core Ultra 7 155H
- System RAM: 16 GB installed (about 15.5 GiB reported by Windows)
- GPU: Integrated Intel graphics; no NVIDIA GPU. GPU utilization and shared graphics memory were not measured.
- Ollama: 0.40.16
- Models: Qwen2.5 0.5B, 1.5B, and 3B at Q4_K_M and Q8_0
- Benchmark: 270 request rows across six variants, concurrency 1/2/4/8, and three repeats; zero recorded request errors.
- The prompt measured 158 tokens, slightly above the assignment's suggested 100-150 tokens. Output was capped at 180 tokens.

## Findings
- First bottleneck observed: Queueing/serving capacity under concurrency. TTFT rose sharply while aggregate throughput stayed nearly flat. This run does not isolate CPU compute from memory bandwidth, and it did not measure Intel GPU usage.
- At eight users, median TTFT was 9.85 s (0.5B Q4), 22.66 s (1.5B Q4), and 43.29 s (3B Q4); corresponding Q8 results were 10.19 s, 26.31 s, and 52.13 s.
- Q4_K_M did not double speed. At eight users, batch throughput was about 72.9 vs 70.4 tok/s (0.5B Q4 vs Q8), 31.5 vs 27.3 tok/s (1.5B), and 16.7 vs 13.8 tok/s (3B). The Q4 advantage grew with model size in these runs, but remained well below 2x.
- Concurrency increased latency much more than total throughput. For example, 3B Q4 throughput was about 16.4 tok/s at one user and 16.7 tok/s at eight users, while median TTFT rose from 89 ms to 43.3 s.
- The CSV's memory measure is total system RAM in use, not memory attributable to the model. It varied roughly from 10 to 15 GB and should not be used to claim the exact RAM savings from quantization. NVIDIA VRAM is not applicable; Intel shared graphics memory was not sampled.

## Qualitative spot check
- The refreshed run contains 24 responses with zero request errors. All six arithmetic answers gave 273 with the 350-token cap.
- Code: 0.5B Q4 returned 4 instead of 3 for `[4, 1, 4, 3]` because it did not remove duplicates before selecting the second-largest value. 0.5B Q8 selected the second-smallest value and included a failing test expectation. 1.5B Q4 and both 3B variants handled the sample correctly; 1.5B Q8 did not handle a list with fewer than two distinct values.
- Instruction following: 0.5B Q4 recommended unplugging the server, an unsafe step. The 1.5B Q8 response changed configuration instead of restarting the server. The 3B responses followed the requested three-step format more closely.
- Factual recall: 0.5B Q4 incorrectly described RAM as built into the CPU. The larger-model answers were broadly accurate; the 0.5B Q8 answer gave a RAM stick as its example rather than showing RAM use by a running program.

## Artifacts
- `benchmark_results.csv`
- `plot_ttft_vs_concurrency.png`
- `plot_memory_vs_model_size.png`
- `spot_check_results.json`
