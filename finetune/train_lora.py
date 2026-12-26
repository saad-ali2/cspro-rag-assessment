"""Train the LoRA adapter.  python -m finetune.train_lora"""
import json
import math
import platform
import random
import time
from importlib.metadata import version
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

from .common import load_base, load_config, load_rows, prompt_text


def encode(tokenizer, row: dict, max_length: int) -> tuple[list[int], list[int]]:
    prompt = tokenizer(prompt_text(tokenizer, row), add_special_tokens=False)["input_ids"]
    target = tokenizer(json.dumps(row["target"]) + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if len(prompt) + len(target) > max_length:
        raise ValueError(f"example has {len(prompt) + len(target)} tokens, above max_length {max_length}")
    return prompt + target, [-100] * len(prompt) + target  # loss on the answer only


def collate(batch, pad_id: int, device):
    width = max(len(ids) for ids, _ in batch)
    pad = [width - len(ids) for ids, _ in batch]
    return {
        "input_ids": torch.tensor([ids + [pad_id] * p for (ids, _), p in zip(batch, pad)], device=device),
        "attention_mask": torch.tensor([[1] * len(ids) + [0] * p for (ids, _), p in zip(batch, pad)], device=device),
        "labels": torch.tensor([labels + [-100] * p for (_, labels), p in zip(batch, pad)], device=device),
    }


def main() -> None:
    cfg = load_config()
    t, l = cfg["training"], cfg["lora"]
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    tokenizer, model = load_base(cfg)
    model = get_peft_model(model, LoraConfig(
        r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"], target_modules=l["target_modules"],
        task_type="CAUSAL_LM"))
    # Adapter weights in float32: small updates are lost to rounding in bfloat16.
    parameters = [p for p in model.parameters() if p.requires_grad]
    for p in parameters:
        p.data = p.data.float()
    trainable, total = model.get_nb_trainable_parameters()

    data = [encode(tokenizer, row, t["max_length"]) for row in load_rows("train")]
    steps = t["epochs"] * math.ceil(len(data) / t["batch_size"])
    optimizer = torch.optim.AdamW(parameters, lr=t["learning_rate"], weight_decay=t["weight_decay"])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / t["warmup_steps"], max(0.0, (steps - s) / max(1, steps - t["warmup_steps"]))))

    model.train()
    history, step, started = [], 0, time.time()
    for _ in range(t["epochs"]):
        random.shuffle(data)
        for i in range(0, len(data), t["batch_size"]):
            batch = collate(data[i:i + t["batch_size"]], tokenizer.pad_token_id, model.device)
            with torch.autocast(model.device.type, dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, t["max_grad_norm"])
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            history.append(round(loss.item(), 4))
            if step % 10 == 0 or step == steps:
                print(f"step {step}/{steps} loss {sum(history[-10:]) / len(history[-10:]):.4f} "
                      f"{time.time() - started:.0f}s", flush=True)

    model.save_pretrained(cfg["output_dir"])
    results = Path("finetune/results")
    results.mkdir(exist_ok=True)
    (results / "training_log.json").write_text(json.dumps({
        "config": cfg, "steps": steps, "trainable_parameters": trainable, "total_parameters": total,
        "train_seconds": round(time.time() - started, 1), "device": str(model.device),
        "versions": {p: version(p) for p in ("torch", "transformers", "peft", "tokenizers")},
        "python": platform.python_version(), "loss_per_step": history}, indent=1) + "\n")


if __name__ == "__main__":
    main()
