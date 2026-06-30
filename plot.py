import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

COLORS = {"fp16": "#2563eb", "fp8": "#d97706", "int4": "#16a34a"}
RATE_ORDER = ["1", "2", "4", "8", "16", "inf"]
RATE_LABELS = ["1", "2", "4", "8", "16", "∞"]

results_dir = Path("results")
plots_dir = Path("plots")
plots_dir.mkdir(exist_ok=True)

pattern = re.compile(r"_(fp16|fp8|int4)_rate(\w+)_")

# {precision: {rate_str: result_dict}}
data: dict[str, dict[str, dict]] = {}
for f in results_dir.iterdir():
    m = pattern.search(f.name)
    if not m:
        continue
    precision, rate = m.group(1), m.group(2)
    with open(f) as fh:
        data.setdefault(precision, {})[rate] = json.load(fh)

x_pos = list(range(len(RATE_ORDER)))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
fig.suptitle("Qwen3-VL-4B-Instruct · vLLM · text-only", fontsize=12, y=1.02)

for precision in ("fp16", "fp8", "int4"):
    if precision not in data:
        continue
    rates = data[precision]
    throughput = [rates[r]["output_throughput"] if r in rates else None for r in RATE_ORDER]
    ttft = [rates[r]["mean_ttft_ms"] if r in rates else None for r in RATE_ORDER]
    color = COLORS[precision]
    label = precision.upper()

    ax1.plot(x_pos, throughput, marker="o", label=label, color=color, linewidth=2)
    ax2.plot(x_pos, ttft, marker="o", label=label, color=color, linewidth=2)

for ax in (ax1, ax2):
    ax.set_xticks(x_pos)
    ax.set_xticklabels(RATE_LABELS)
    ax.set_xlabel("Request rate (req/s)")
    ax.legend()
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

ax1.set_title("Output Throughput")
ax1.set_ylabel("Tokens / s")
ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

ax2.set_title("Mean Time to First Token (TTFT)")
ax2.set_ylabel("ms")
ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

plt.tight_layout()
out = plots_dir / "benchmark.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved {out}")
