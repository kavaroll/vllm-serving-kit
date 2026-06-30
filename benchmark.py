import argparse
import json
import subprocess
import urllib.request
from pathlib import Path

REQUEST_RATES = [1, 2, 4, 8, 16, "inf"]

parser = argparse.ArgumentParser()
parser.add_argument("config", help="Config path used to derive precision label (e.g. configs/int4.yaml)")
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--num-prompts", type=int, default=200)
parser.add_argument("--input-type", choices=["text", "image"], default="text")
parser.add_argument("--result-dir", default="results")
args = parser.parse_args()

precision = Path(args.config).stem  # "int4", "fp8", "fp16"
base_url = f"http://localhost:{args.port}"

with urllib.request.urlopen(f"{base_url}/v1/models") as resp:
    model_id = json.loads(resp.read())["data"][0]["id"]

model_name = Path(model_id).name  # e.g. "Qwen3-VL-4B-Instruct"
Path(args.result_dir).mkdir(parents=True, exist_ok=True)

print(f"Model : {model_id}")
print(f"Label : {model_name}_{precision}")
print(f"Rates : {REQUEST_RATES}\n")

for rate in REQUEST_RATES:
    filename = f"{model_name}_{precision}_rate{rate}_{args.input_type}"
    cmd = [
        "vllm", "bench", "serve",
        "--model", model_id,
        "--base-url", base_url,
        "--num-prompts", str(args.num_prompts),
        "--request-rate", str(rate),
        "--save-result",
        "--result-dir", args.result_dir,
        "--result-filename", filename,
    ]
    print(f"[rate={rate}] {filename}.json")
    subprocess.run(cmd, check=True)

print(f"\nAll results saved to {args.result_dir}/")
