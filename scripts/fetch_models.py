"""Download the open-weight models from Docker Hub's public `ai/` namespace.

Alternative to `ollama pull` / Hugging Face for networks that block those hosts.
Every blob is pinned by digest and verified with SHA-256 before it is used.

    python scripts/fetch_models.py            # GGUF + embeddings (serving)
    python scripts/fetch_models.py --train    # also the safetensors used for LoRA
"""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1] / "models"
QWEN, NOMIC = "ai/qwen3", "ai/nomic-embed-text-v1.5"

# (repository, sha256, destination)
SERVE = [
    (QWEN, "e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c", "qwen3-0.6b-gguf/Qwen3-0.6B-Q8_0.gguf"),
    (NOMIC, "f7af6f66802f4df86eda10fe9bbcfc75c39562bed48ef6ace719a251cf1c2fdb", "nomic-embed-text-gguf/nomic-embed-text-v1.5.f16.gguf"),
]
TRAIN = [
    (QWEN, "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd", "qwen3-0.6b/config.json"),
    (QWEN, "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2", "qwen3-0.6b/generation_config.json"),
    (QWEN, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5", "qwen3-0.6b/merges.txt"),
    (QWEN, "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b", "qwen3-0.6b/model.safetensors"),
    (QWEN, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4", "qwen3-0.6b/tokenizer.json"),
    (QWEN, "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101", "qwen3-0.6b/tokenizer_config.json"),
    (QWEN, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", "qwen3-0.6b/vocab.json"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def fetch(item: tuple[str, str, str]) -> str:
    repo, digest, relative = item
    target = ROOT / relative
    if target.exists() and sha256(target) == digest:
        return f"cached      {relative}"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        token = client.get(
            "https://auth.docker.io/token",
            params={"service": "registry.docker.io", "scope": f"repository:{repo}:pull"},
        ).raise_for_status().json()["token"]
        url = f"https://registry-1.docker.io/v2/{repo}/blobs/sha256:{digest}"
        with client.stream("GET", url, headers={"Authorization": f"Bearer {token}"}) as response:
            response.raise_for_status()
            with partial.open("wb") as out:
                for block in response.iter_bytes(1 << 20):
                    out.write(block)
    if (actual := sha256(partial)) != digest:
        partial.unlink()
        raise SystemExit(f"checksum mismatch for {relative}: {actual}")
    partial.rename(target)
    return f"downloaded  {relative}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="also fetch safetensors for LoRA training")
    args = parser.parse_args()
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(fetch, SERVE + (TRAIN if args.train else [])):
            print(line, flush=True)
