"""Generate random demo API keys. Only hashes are read by the service; var/ is git-ignored."""
import json
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.auth import hash_key  # noqa: E402

VAR = Path("var")
USERS = [("ALD_ADMIN", "aldermoor", "admin"), ("ALD_VIEWER", "aldermoor", "viewer"),
         ("QUI_ADMIN", "quillfern", "admin"), ("QUI_VIEWER", "quillfern", "viewer")]

if __name__ == "__main__":
    VAR.mkdir(exist_ok=True)
    keys = {name: secrets.token_urlsafe(24) for name, _, _ in USERS}
    (VAR / "principals.json").write_text(json.dumps(
        [{"name": n.lower(), "tenant_id": t, "role": r, "key_sha256": hash_key(keys[n])} for n, t, r in USERS],
        indent=2))
    env = VAR / "demo_keys.env"
    env.write_text("".join(f"{name}={key}\n" for name, key in keys.items()))
    env.chmod(0o600)
    print("Wrote var/principals.json (hashes) and var/demo_keys.env (keys). Load with: source var/demo_keys.env")
