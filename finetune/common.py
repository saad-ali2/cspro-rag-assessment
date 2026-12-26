import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch  # noqa: E402
import yaml  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from app.prompting import build_messages  # noqa: E402


def load_config(path: str = "finetune/config.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def load_rows(name: str) -> list[dict]:
    return [json.loads(line) for line in Path(f"finetune/data/{name}.jsonl").read_text().splitlines()]


def load_base(cfg: dict):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], dtype=torch.bfloat16).to(device)
    return tokenizer, model


def prompt_text(tokenizer, row: dict) -> str:
    """Exactly the prompt the service sends, with Qwen3's thinking mode switched off."""
    messages = build_messages(row["question"], [tuple(s) for s in row["sources"]])
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
