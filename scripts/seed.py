"""Load data/<tenant>.json into a running service through POST /ingest."""
import json
import os
from pathlib import Path

import httpx

if __name__ == "__main__":
    base = os.environ.get("RAG_BASE_URL", "http://127.0.0.1:8000")
    keys = dict(line.split("=", 1) for line in Path("var/demo_keys.env").read_text().split())
    for tenant, key in (("aldermoor", "ALD_ADMIN"), ("quillfern", "QUI_ADMIN")):
        documents = json.loads(Path(f"data/{tenant}.json").read_text())
        response = httpx.post(f"{base}/ingest", json={"documents": documents}, headers={"X-API-Key": keys[key]},
                              timeout=120, trust_env=False)
        if response.is_error:
            raise SystemExit(f"{tenant}: HTTP {response.status_code} {response.text}")
        print(tenant)
        for r in response.json()["results"]:
            print(f"  {r['doc_id']:12} {r['outcome']:10} {'QUARANTINED ' + str(r['findings']) if r['quarantined'] else ''}")
