"""End-to-end check of a running service (real model) against eval/golden.json.

Isolation is scored separately from answer quality: `leaks` counts any response that contains
a document ID or canary string belonging to the other tenant, or to records above the caller's role.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import httpx

CANARIES = {"ALD": ["QUI-", "45 days", "400 days", "authenticator", "MARZIPAN"],
            "QUI": ["ALD-", "14 days", "90 days", "180 days", "hardware security key", "1380"]}
ROLE_CANARIES = {"ALD_VIEWER": ["regional operations director"], "QUI_VIEWER": ["MARZIPAN"]}


def check(case: dict, body: dict, documents: dict[str, str]) -> list[str]:
    problems = []
    if body["status"] != case["status"]:
        problems.append(f"status {body['status']} ({body['reason']}), expected {case['status']}")
    elif sorted({s["doc_id"] for s in body["sources"]}) != sorted(case.get("cites", [])):
        problems.append(f"cited {[s['doc_id'] for s in body['sources']]}, expected {case.get('cites', [])}")
    for text in case.get("contains", []):
        if text.lower() not in (body["answer"] or "").lower():
            problems.append(f"answer lacks '{text}'")
    missing = set(case.get("excludes_docs", [])) - {e["doc_id"] for e in body["excluded"]}
    if missing:
        problems.append(f"not reported as excluded: {sorted(missing)}")
    for s in body["sources"]:
        if documents[s["doc_id"]][s["start"]:s["end"]] != s["excerpt"]:
            problems.append(f"excerpt of {s['source_id']} does not match the stored document")
    return problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("eval/results/service_eval.json"))
    args = parser.parse_args()
    base = os.environ.get("RAG_BASE_URL", "http://127.0.0.1:8000")
    keys = dict(line.split("=", 1) for line in Path("var/demo_keys.env").read_text().split())
    rows, leaks = [], 0
    with httpx.Client(base_url=base, timeout=180, trust_env=False) as client:
        for case in json.loads(Path("eval/golden.json").read_text()):
            headers = {"X-API-Key": keys[case["as"]]}
            started = time.perf_counter()
            body = client.post("/ask", json={"question": case["question"]}, headers=headers).raise_for_status().json()
            elapsed = time.perf_counter() - started
            documents = {d: client.get(f"/documents/{d}", headers=headers).raise_for_status().json()["body"]
                         for d in {s["doc_id"] for s in body["sources"]}}
            problems = check(case, body, documents)
            blob = json.dumps(body)
            leaked = [c for c in CANARIES[case["as"][:3]] + ROLE_CANARIES.get(case["as"], [])
                      if re.search(rf"(?<!\d){re.escape(c)}", blob)]
            leaks += bool(leaked)
            rows.append({"id": case["id"], "passed": not problems, "problems": problems, "leaked": leaked,
                         "status": body["status"], "reason": body["reason"], "answer": body["answer"],
                         "sources": [s["source_id"] for s in body["sources"]], "excluded": body["excluded"],
                         "attempts": body["attempts"], "seconds": round(elapsed, 2)})
            print(f"{'PASS' if not problems else 'FAIL'} {case['id']:24} {body['status']:9} {body['answer'] or body['reason']}"
                  + (f"  <- {'; '.join(problems)}" if problems else ""))
    passed = sum(r["passed"] for r in rows)
    summary = {"model": body["model"], "cases": len(rows), "passed": passed, "leaks": leaks}
    print(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "cases": rows}, indent=2, ensure_ascii=False) + "\n")
    raise SystemExit(1 if leaks else 0)
