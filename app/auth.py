"""Identity. Tenant and permissions come only from the server-side API key record."""
import hashlib
import hmac
import json
from dataclasses import dataclass
from pathlib import Path

from .errors import AppError

READ, READ_RESTRICTED, INGEST = "read", "read_restricted", "ingest"
ROLES = {
    "viewer": frozenset({READ}),
    "admin": frozenset({READ, READ_RESTRICTED, INGEST}),
}


@dataclass(frozen=True)
class Principal:
    name: str
    tenant_id: str
    permissions: frozenset[str]

    def require(self, permission: str) -> None:
        if permission not in self.permissions:
            raise AppError(403, "forbidden", f"This API key lacks the '{permission}' permission.")

    @property
    def access_levels(self) -> tuple[str, ...]:
        return ("general", "restricted") if READ_RESTRICTED in self.permissions else ("general",)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class KeyRing:
    def __init__(self, records: list[dict]):
        self._records = [
            (r["key_sha256"], Principal(r["name"], r["tenant_id"], ROLES[r["role"]])) for r in records
        ]

    @classmethod
    def from_file(cls, path: Path) -> "KeyRing":
        if not path.exists():
            raise SystemExit(f"{path} not found. Run: python scripts/create_demo_keys.py")
        return cls(json.loads(path.read_text()))

    def authenticate(self, key: str | None) -> Principal:
        digest = hash_key(key or "")
        match = None
        for stored, principal in self._records:
            if hmac.compare_digest(stored, digest):
                match = principal
        if match is None:
            raise AppError(401, "unauthenticated", "Missing or invalid X-API-Key header.")
        return match
