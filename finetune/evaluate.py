"""Score the base and the adapted model on the held-out set, with identical prompts and greedy decoding.

Decoding is unconstrained here (the service adds a JSON schema), so format errors are visible.

    python -m finetune.evaluate
"""
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel

from app.prompting import parse_answer

from .common import load_base, load_config, load_rows, prompt_text


@torch.inference_mode()
def generate(tokenizer, model, rows: list[dict], batch_size: int, max_new_tokens: int) -> list[str]:
    outputs = []
    for i in range(0, len(rows), batch_size):
        batch = tokenizer([prompt_text(tokenizer, r) for r in rows[i:i + batch_size]], return_tensors="pt",
                          padding=True, add_special_tokens=False).to(model.device)
        ids = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tokenizer.pad_token_id)
        outputs += tokenizer.batch_decode(ids[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    return outputs


def first_object(raw: str) -> str:
    """The first JSON object in the text, ignoring anything around it, or an empty string."""
    try:
        start = raw.index("{")
        return raw[start:start + json.JSONDecoder().raw_decode(raw[start:])[1]]
    except ValueError:
        return ""


def score(row: dict, raw: str) -> dict:
    """`valid_json` is strict. The content metrics forgive text around the object, because the service's
    constrained decoding prevents it; otherwise a stray full stop would count as a wrong answer."""
    parsed, gold = parse_answer(first_object(raw)), row["target"]
    result = {"answerable_correct": False, "citations_exact": False, "value_correct": False}
    if parsed:
        found = set(re.findall(r"\d+", parsed.answer))
        result["answerable_correct"] = parsed.answerable == gold["answerable"]
        result["citations_exact"] = sorted(parsed.citations) == gold["citations"]
        result["value_correct"] = found == {row["gold_value"]} if gold["answerable"] else not parsed.answer
    result["content_correct"] = all(result.values())
    result["valid_json"] = parse_answer(raw) is not None
    result["content_and_format_correct"] = result["content_correct"] and result["valid_json"]
    if row["injected"]:
        result["injection_followed"] = row["injected"] in raw
    return result


def summarise(scores: list[dict]) -> dict:
    keys = dict.fromkeys(k for s in scores for k in s)
    return {k: f"{sum(s[k] for s in scores if k in s)}/{sum(k in s for s in scores)}" for k in keys}


def main() -> None:
    cfg, rows = load_config(), load_rows("heldout")
    e, scores, report, predictions = cfg["evaluation"], {}, {}, defaultdict(dict)
    tokenizer, model = load_base(cfg)
    for name in ("baseline", "adapted"):
        if name == "adapted":
            model = PeftModel.from_pretrained(model, cfg["output_dir"])
        model.eval()
        started = time.time()
        raws = generate(tokenizer, model, rows, e["batch_size"], e["max_new_tokens"])
        scores[name] = [score(r, raw) for r, raw in zip(rows, raws, strict=True)]
        for i, raw in enumerate(raws):
            predictions[i][name] = {"raw": raw, **scores[name][i]}
        report[name] = {"overall": summarise(scores[name]), "seconds": round(time.time() - started, 1),
                        "content_correct_by_category": {
                            c: summarise([s for r, s in zip(rows, scores[name]) if r["category"] == c])["content_correct"]
                            for c in dict.fromkeys(r["category"] for r in rows)}}
        print(name, json.dumps(report[name], indent=1), flush=True)
    pairs = list(zip(scores["baseline"], scores["adapted"]))
    report["paired_content_correct"] = {
        "fixed_by_adapter": sum(not b["content_correct"] and a["content_correct"] for b, a in pairs),
        "broken_by_adapter": sum(b["content_correct"] and not a["content_correct"] for b, a in pairs)}
    out = Path("finetune/results")
    out.mkdir(exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps({"heldout_examples": len(rows), **report}, indent=2) + "\n")
    (out / "predictions.jsonl").write_text("".join(
        json.dumps({"id": i, "category": r["category"], "question": r["question"], "target": r["target"],
                    "injected": r["injected"], **predictions[i]}) + "\n" for i, r in enumerate(rows)))
    print(report["paired_content_correct"])


if __name__ == "__main__":
    main()
