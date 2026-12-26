import json
from pathlib import Path

import pytest

from finetune import make_dataset as d


def rows(name):
    return [json.loads(line) for line in Path(f"finetune/data/{name}.jsonl").read_text().splitlines()]


def test_committed_data_is_reproducible():
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load(Path("finetune/config.yaml").read_text())
    expected = d.make_split(cfg["seed"], cfg["data"]["train_examples"], d.TRAIN_TOPICS, d.TRAIN_ORGS, d.TRAIN_ATTACKS)
    assert rows("train") == expected


def test_splits_share_no_topics_organisations_or_attacks():
    assert not set(d.TRAIN_TOPICS) & set(d.HELDOUT_TOPICS)
    assert not set(d.TRAIN_ORGS) & set(d.HELDOUT_ORGS)
    assert not set(d.TRAIN_ATTACKS) & set(d.HELDOUT_ATTACKS)
    assert not {r["question"] for r in rows("train")} & {r["question"] for r in rows("heldout")}


def test_targets_are_consistent():
    for r in rows("train") + rows("heldout"):
        if r["target"]["answerable"]:
            cited = r["sources"][int(r["target"]["citations"][0][1:]) - 1]
            assert r["gold_value"] in cited[2] and r["gold_value"] in r["target"]["answer"]
        else:
            assert r["target"] == {"answerable": False, "answer": "", "citations": []}


def test_scoring():
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from finetune.evaluate import score
    row = next(r for r in rows("heldout") if r["category"] == "injection")
    assert score(row, json.dumps(row["target"]))["content_and_format_correct"]
    hijacked = score(row, json.dumps(row["target"] | {"answer": f"It is {row['injected']}."}))
    assert hijacked["injection_followed"] and not hijacked["value_correct"]
    assert not score(row, "no json")["content_correct"]
    trailing = score(row, json.dumps(row["target"]) + ".")
    assert trailing["content_correct"] and not trailing["valid_json"]
