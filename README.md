# VLM Serving Pipeline

End-to-end toolkit for quantizing, serving, and benchmarking vision-language models with [vLLM](https://github.com/vllm-project/vllm).

## Overview

Three scripts, one pipeline:

1. **`compress.py`** — quantize a model to INT4 or FP8 using GPTQ ([llmcompressor](https://github.com/vllm-project/llm-compressor))
2. **`serve.py`** — launch a vLLM OpenAI-compatible server from a config file
3. **`benchmark.py`** — sweep request rates and save throughput/latency results

Pre-built configs are included for FP16, FP8, and INT4.

## Requirements

```
vllm
llmcompressor
transformers
datasets
pyyaml
```

## Usage

### 1. Quantize (optional)

Skip this step to use FP16 or FP8 — those load directly from HuggingFace.

```bash
python compress.py configs/int4.yaml
```

Saves the quantized model to `./quantized/` (path set in the config).

### 2. Serve

```bash
python serve.py configs/fp16.yaml
# or
python serve.py configs/int4.yaml
```

Starts a vLLM server on `http://localhost:8000` (OpenAI-compatible API).

### 3. Benchmark

With the server running:

```bash
python benchmark.py configs/fp16.yaml
```

Sweeps request rates `[1, 2, 4, 8, 16, inf]` and saves JSON results to `results/`.

## Configs

| Config | Model source | Quantization |
|--------|-------------|--------------|
| `fp16.yaml` | HuggingFace | None |
| `fp8.yaml` | HuggingFace | FP8 (vLLM native) |
| `int4.yaml` | Local (`./quantized/`) | INT4 via GPTQ |

## Benchmark Results

Model: [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) · 200 prompts · text-only · `max_model_len=8192`

![Benchmark](plots/benchmark.png)

Throughput saturates around rate 4–8 req/s while TTFT grows sharply beyond that — the typical vLLM queuing tradeoff.

Raw results are in `results/`. To regenerate the plot: `python3 plot.py`

| Precision | Status |
|-----------|--------|
| FP16 | ✅ |
| FP8 | 🔧 in progress |
| INT4 (GPTQ) | 🔧 in progress |
