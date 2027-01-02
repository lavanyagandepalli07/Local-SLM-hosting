# Local SLM hosting and inference findings

## Hardware and setup
- Operating system:
- CPU:
- System RAM:
- GPU and VRAM:
- Ollama version:
- Models tested: Qwen2.5 0.5B, 1.5B, and 3B at Q4_K_M and Q8_0

## Findings
- First bottleneck observed:
- What changed from Q4_K_M to Q8_0:
- Did Q4_K_M double speed? Include the measured evidence:
- Behavior at 1, 2, 4, and 8 concurrent users:

## Qualitative spot check
- Review `spot_check_results.json` and note any arithmetic errors, missed instructions, or other visible differences here.

## Artifacts
- `benchmark_results.csv`
- `plot_ttft_vs_concurrency.png`
- `plot_memory_vs_model_size.png`
- `spot_check_results.json`
