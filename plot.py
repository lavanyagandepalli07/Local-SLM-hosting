import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the data
df = pd.read_csv("benchmark_results.csv")

# Group by Model and Concurrency to get averages
df_avg = df.groupby(['Model', 'Concurrency']).agg({
    'TTFT (ms)': 'mean',
    'TPS / User': 'mean',
    'Peak_RAM_MB': 'mean'
}).reset_index()

# Plot 1: TTFT vs. Concurrency
plt.figure(figsize=(10, 6))
for model in df_avg['Model'].unique():
    subset = df_avg[df_avg['Model'] == model]
    plt.plot(subset['Concurrency'], subset['TTFT (ms)'], marker='o', label=model)
plt.title('TTFT vs. Concurrency')
plt.xlabel('Number of Concurrent Users')
plt.ylabel('Time to First Token (ms)')
plt.grid(True)
plt.legend()
plt.savefig('plot_ttft_vs_concurrency.png')
print("Saved: plot_ttft_vs_concurrency.png")

# Plot 2: Peak Memory & Throughput vs. Model Size
# We'll use the average across all concurrency levels for this
model_summary = df_avg.groupby('Model').agg({
    'TPS / User': 'mean',
    'Peak_RAM_MB': 'mean'
}).reset_index()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Throughput Plot
ax1.bar(model_summary['Model'], model_summary['TPS / User'], color='skyblue')
ax1.set_title('Avg TPS per User')
ax1.set_ylabel('Tokens Per Second')

# Memory Plot
ax2.bar(model_summary['Model'], model_summary['Peak_RAM_MB'], color='salmon')
ax2.set_title('Avg Peak Memory')
ax2.set_ylabel('MB')

plt.tight_layout()
plt.savefig('plot_memory_vs_model_size.png')
print("Saved: plot_memory_vs_model_size.png")
plt.show()
