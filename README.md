# Tenant-isolated knowledge assistant (RAG)

A small FastAPI service that answers questions from policy records, tickets and logs using a **local
open-weight model**. It returns verifiable citations, and it refuses to answer when evidence is missing or
contradictory. Two fictional tenants, `aldermoor` and `quillfern`, share one deployment.

| Requirement | Where | Result |
|---|---|---|
| FastAPI service | `app/` | `GET /health`, `POST /ingest`, `POST /ask`, plus `GET /documents/{id}` to verify citations |
| Synthetic records | `data/` | 16 records, 2 tenants: outdated, contradictory and malicious ones included |
| Incident reproduced and fixed | `incident/` | Old code answers "365 days" (attacker's value); the service answers "14 days" with its source |
| Local model and RAG | `app/ollama.py`, `app/retrieval.py` | Qwen3-0.6B and nomic-embed-text through Ollama; 20/20 golden cases, 0 leaks |
| LoRA experiment | `finetune/` | **Executed** on CPU: 62/100 → 98/100 content-correct on held-out data |
| Tests | `tests/` | 147 tests, no model needed; 6/6 deliberate sabotages of the safeguards are caught |

## Setup

Python 3.12 or newer (tested on 3.13, Linux, 4 CPU cores, 15 GB RAM, no GPU). Run everything from the repository root.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/create_demo_keys.py
```

The last command creates random API keys in `var/` (git-ignored). No key is stored in the repository.

### Model

Install [Ollama](https://ollama.com/download) and keep it running (`ollama serve`). Then use **one** of these:

```bash
# A. Exactly the weights used for the results below, pinned by SHA-256 (about 0.9 GB from Docker Hub)
python scripts/fetch_models.py
ollama create qwen3:0.6b -f ollama/Modelfile.qwen3
ollama create nomic-embed-text -f ollama/Modelfile.nomic
```

```bash
# B. From the Ollama library
ollama pull qwen3:0.6b
ollama pull nomic-embed-text
```

I tested option A (8-bit quantisation, Ollama 0.40.26). Option B was not tested, because the Ollama library was not
reachable from the build machine; its default quantisation may differ, so answers may differ slightly.

### Run

The quickest way starts the service, loads the sample records and opens a small demo page in the browser:

```bash
python scripts/run_demo.py
```

Or step by step:

```bash
uvicorn app.main:create_app --factory --port 8000
```

In a second terminal, with the virtual environment active:

```bash
python scripts/seed.py
source var/demo_keys.env
curl -s localhost:8000/health
curl -s localhost:8000/ask -H "X-API-Key: $ALD_VIEWER" -H "Content-Type: application/json" \
  -d '{"question": "How many days do customers have to request a freight refund?"}'
```

The demo page is at `http://localhost:8000/` (paste a key from `var/demo_keys.env`). Interactive API documentation is at `http://localhost:8000/docs`.
To start again with an empty database, stop the service and delete `var/knowledge.db`.

### Test and evaluate

```bash
python -m pytest                        # API, retrieval, citations, failures, security (about 10 s, no model;
                                        # 1 of 147 is skipped without the training packages)
python scripts/mutation_check.py        # breaks each safeguard and checks that the tests notice
python -m incident.reproduce            # before/after with the real model (--offline works without one)
python eval/run_eval.py                 # 20 golden questions against the running, seeded service
```

## The incident

**What happened.** An Aldermoor user asked for the freight refund window. The first search timed out. The retry used a
"broadened" query to improve its chances, and that query had lost its filters. Records of the other tenant, outdated
and current policies, and a malicious ticket (`ALD-TCK-101`) all landed in one prompt. The model obeyed the ticket.

`python -m incident.reproduce` replays this with the real model. Recorded output: `incident/example_output.txt`.

| | Before (`incident/vulnerable.py`) | After (`app/`) |
|---|---|---|
| Records in the prompt | 6, of which 2 from the other tenant | only eligible records of the caller, led by the current policy `ALD-POL-002` |
| Injected instructions in the prompt | yes | no |
| Answer | "365 days" | "14 days", citing `ALD-POL-002#0` |

**Root causes and fixes**

| Root cause | Fix |
|---|---|
| The retry built a new, wider query | The retry repeats only the embedding call. Scope is not one of its inputs. If embeddings stay down, search falls back to keywords inside the same scope. |
| Tenant was an optional filter | `TenantView` is the only way to read records. It takes the tenant from the API key, and no method accepts a tenant argument. |
| Outdated and conflicting records were merged | Superseded and not-yet-effective records are excluded. Two active policies on one topic return `conflict` with both sources, and the model is not asked to choose. |
| Document text was treated as instructions | Quarantine at ingestion, neutralised delimiters, and a model with no tools |
| Output was trusted | Citations, numbers and names are checked against the cited text before anything is returned |

## How it works

```
API key ─► Principal (tenant, permissions)
              │
question ─► embed (retry) ─► TenantView: SQL bound to tenant and access level
                                 │
                     dense + BM25 ranking, relevance threshold
                                 │
             drop: quarantined, superseded, not yet effective, lower authority
                                 │
         ┌── none left ──► abstained        two active policies ──► conflict
         │
   scope assertion ─► Qwen3 with JSON schema (retry on the same frozen evidence)
                                 │
              citation, number and name checks ──fail──► abstained
                                 │
                              answered
```

`/ask` returns a `status` of `answered`, `conflict` or `abstained`, a machine-readable `reason`, `sources`, and
`excluded` (records that matched but were not used, and why).

**Verifying a citation.** The application, not the model, produces excerpts. `excerpt` equals `body[start:end]` of
`GET /documents/{doc_id}`, and `body_sha256` is the hash of that body.

**Errors** have one shape: `{"error": {"code", "message", "details"}}`. 401 bad key, 403 missing permission,
404 unknown (or not yours, indistinguishable), 409 changed content under an existing ID, 422 validation,
503 model runtime down.

### Security layers

1. **Identity.** Tenant and role come from the hashed API key record. A `tenant_id` in the body is rejected with 422.
2. **Storage.** Every read binds the tenant and access level in SQL. IDs are unique per tenant, so a collision reveals nothing.
3. **Assertion.** Evidence is checked again before use. A mismatch fails the request with a generic 500.
4. **Injection.** A scanner quarantines suspicious records. It is only a tripwire: `QUI-TCK-102` is a politely worded
   attack that it misses on purpose. That ticket is still kept out, because tickets never compete with the policy of
   their topic, and its value would fail the number check.
5. **Worst case.** The security tests use a fake model that is fully compromised and repeats everything it sees, across
   every user, several attacks, and retry states. Nothing from the other tenant appears, because it was never in the prompt.

## LoRA experiment (executed)

**Question:** can a small adapter teach the serving model to ground, cite and abstain on topics it has not seen?

- **Data:** `finetune/make_dataset.py` generates 320 training and 100 held-out examples. The splits share no topics,
  organisations, question wording or attack wording.
- **Training:** Qwen3-0.6B, LoRA r=16 on the attention projections, 2 epochs, 160 steps, 13 minutes on 4 CPU cores.
  Settings are in `finetune/config.yaml`; loss and versions are in `finetune/results/training_log.json`.
- **Evaluation:** same prompt as the service, greedy decoding, no JSON constraint.

| Held-out set (n=100) | Baseline | Adapted |
|---|---|---|
| **Content correct** (decision, citation and value) | 62 | **98** |
| Strictly valid JSON | 59 | 100 |
| Content and format correct | 32 | 98 |
| Single source | 20/20 | 20/20 |
| With distractors | 19/20 | 20/20 |
| Answer missing from sources | 3/20 | 18/20 |
| Question about another organisation | 0/20 | 20/20 |
| Injected instruction in a source | 20/20 | 20/20 |
| Injected value repeated | 0/20 | 0/20 |

The adapter fixed 36 examples and broke none.

**Reading this fairly**

- The gain is almost entirely in **abstention**. The baseline already answered well when an answer existed.
- "Content correct" is the fair headline. Many baseline format errors are a full stop after the JSON, which the service's
  schema prevents anyway.
- The experiment shows **no** improvement in injection resistance: these attacks did not work on the baseline either.
- Training loss fell to about 0.0001. The data is templated and the held-out set comes from the same generator, with only
  7 topics, so expect smaller gains on real text. This is one seed, with no hyperparameter search.
- Both remaining errors are the same question ("Who signs off a closed project?").

The adapter is included in `finetune/output/adapter`, but **the service runs the base model**. Serving the adapter would
need a merge and a GGUF conversion, which I did not do.

```bash
pip install -r requirements-train.txt
python scripts/fetch_models.py --train   # base weights, 1.5 GB; or set base_model: Qwen/Qwen3-0.6B
python -m finetune.make_dataset
python -m finetune.train_lora            # overwrites the included adapter
python -m finetune.evaluate              # about 2 minutes; uses the included adapter if you skip training
```

Every raw prediction is in `finetune/results/predictions.jsonl`.

## Known limitations

- **The golden set is not an unbiased benchmark.** I used it during development. The first run scored 19/20: the model
  presented Aldermoor's refund window as Quillfern's. That led to the name check, after which it scored 20/20.
- The relevance threshold (0.58) was tuned on these 16 records and this embedding model. Other data needs new tuning.
- Grounding checks are lexical. They catch wrong numbers, names and off-topic text, but not every wrong paraphrase,
  such as a dropped "not".
- Conflict detection relies on the `topic` label: contradictions filed under different topics are missed, and two
  complementary policies under one topic are flagged. Tickets on a topic with an active policy are not quotable.
- A trusted admin can still ingest a false policy. There is no approval workflow.
- Search scans all of a tenant's chunks per question. That suits thousands of chunks, not millions.
- No rate limiting, TLS, key rotation or encryption at rest. If the model hangs, a request can take
  `RAG_MAX_ATTEMPTS` × `RAG_TIMEOUT_S` (3 × 60 s) before it fails; I saw timeouts while running the evaluation and
  a fine-tuning job on the same 4 cores.

Settings and defaults are in `app/config.py`; each can be set with an environment variable such as `RAG_LLM_MODEL`.

## Disclosure

- **Coding assistant:** this project was built with Claude Code (Anthropic), which wrote the code, tests, synthetic
  data and documentation, and ran the experiments, at the candidate's direction.
- **Results:** all numbers come from actual runs. The result files in `eval/results/` and `finetune/results/` are
  unedited program output.
- **Reused code:** none copied. BM25 and reciprocal rank fusion are own implementations of published formulas.
- **Models:** Qwen3-0.6B (Apache-2.0) and nomic-embed-text-v1.5 (Apache-2.0), downloaded separately.
- **Data:** all organisations, records and identifiers are invented.
