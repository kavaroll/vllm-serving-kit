import argparse
import yaml
from pathlib import Path
from transformers import AutoProcessor, AutoModelForVision2Seq
from datasets import load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

parser = argparse.ArgumentParser()
parser.add_argument("config", help="Path to YAML config with a compress key (e.g. configs/int4.yaml)")
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

c = cfg["compress"]
output = c["save_path"]

print(f"Loading {c['base_model']}...")
model = AutoModelForVision2Seq.from_pretrained(c["base_model"], torch_dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained(c["base_model"], trust_remote_code=True)

ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)

oneshot(
    model=model,
    dataset=ds,
    recipe=GPTQModifier(targets="Linear", scheme=c["scheme"], ignore=["lm_head"]),
    max_seq_length=2048,
    num_calibration_samples=c["calibration_samples"],
)

Path(output).mkdir(parents=True, exist_ok=True)
model.save_pretrained(output)
processor.save_pretrained(output)
print(f"Saved to {output}")
