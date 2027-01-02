import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv("benchmark_results.csv")
df = df[df["error"].fillna("") == ""]
if df.empty:
    raise SystemExit("No successful benchmark rows found.")

summary = (
    df.groupby(["model_label", "params_b", "quantization", "concurrency"], as_index=False)
    .agg(
        ttft_ms=("ttft_ms", "median"),
        batch_total_tps=("batch_total_tps", "median"),
        peak_system_ram_mb=("peak_system_ram_mb", "max"),
        peak_gpu_vram_mb=("peak_gpu_vram_mb", "max"),
    )
)

# Plot 1: TTFT versus concurrency, with Q4 and Q8 shown for each size.
fig, ax = plt.subplots(figsize=(10, 6))
for (model, quant), group in summary.groupby(["model_label", "quantization"]):
    group = group.sort_values("concurrency")
    ax.plot(group["concurrency"], group["ttft_ms"], marker="o", label=f"{model} {quant}")
ax.set(title="TTFT vs. Concurrency", xlabel="Concurrent users", ylabel="Median TTFT (ms)")
ax.set_xticks([1, 2, 4, 8])
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("plot_ttft_vs_concurrency.png", dpi=160)
plt.close(fig)

# Plot 2: Peak RAM and batch total throughput at 8 users versus model size.
eight = summary[summary["concurrency"] == 8]
fig, memory_ax = plt.subplots(figsize=(10, 6))
tps_ax = memory_ax.twinx()
for quant, group in eight.groupby("quantization"):
    group = group.sort_values("params_b")
    memory_ax.plot(group["params_b"], group["peak_system_ram_mb"], marker="o", label=f"{quant} peak RAM")
    tps_ax.plot(group["params_b"], group["batch_total_tps"], marker="s", linestyle="--", label=f"{quant} total tok/s")
memory_ax.set(title="Peak Memory and Throughput vs. Model Size (8 users)", xlabel="Model size (billions of parameters)", ylabel="Peak system RAM (MB)")
tps_ax.set_ylabel("Batch total throughput (tokens/second)")
memory_ax.set_xticks(sorted(eight["params_b"].unique()))
memory_ax.grid(True, alpha=0.3)
lines1, labels1 = memory_ax.get_legend_handles_labels()
lines2, labels2 = tps_ax.get_legend_handles_labels()
memory_ax.legend(lines1 + lines2, labels1 + labels2, loc="best")
fig.tight_layout()
fig.savefig("plot_memory_vs_model_size.png", dpi=160)
plt.close(fig)

print("Saved plot_ttft_vs_concurrency.png")
print("Saved plot_memory_vs_model_size.png")
