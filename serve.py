import argparse
import subprocess
import sys
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("config", help="Path to YAML config (e.g. configs/int4.yaml)")
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

cmd = ["vllm", "serve", cfg.pop("model")]
for key, val in cfg.items():
    if key == "compress" or val is None:
        continue
    cmd += [f"--{key.replace('_', '-')}", str(val)]

print(f"Running: {' '.join(cmd)}")
try:
    subprocess.run(cmd, check=True)
except KeyboardInterrupt:
    sys.exit(0)
