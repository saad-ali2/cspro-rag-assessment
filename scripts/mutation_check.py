"""Break one safeguard at a time in a temporary copy and confirm the test suite notices.

    python scripts/mutation_check.py
"""
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MUTATIONS = {
    "tenant filter removed": ("app/store.py", "d.tenant_id = ? AND d.access", "(d.tenant_id = ? OR 1=1) AND d.access"),
    "access filter removed": ("app/store.py", "AND d.access IN (", "AND '' NOT IN ("),
    "scope assertion removed": ("app/service.py", "            raise TenantIsolationError", "            pass  #"),
    "quarantine ignored": ("app/retrieval.py", "if doc.quarantined:", "if False:"),
    "grounding check removed": (
        "app/service.py", "elif (failure := grounding_failure(answer, evidence.chunks, question)) is None:", "else:"),
    "supersedes crosses tenants": (
        "app/store.py", "WHERE tenant_id = ? AND kind", "WHERE (tenant_id = ? OR 1=1) AND kind"),
}


def run(item) -> tuple[str, bool, str]:
    name, (file, old, new) = item
    with tempfile.TemporaryDirectory() as folder:
        for part in ("app", "incident", "tests", "data"):
            shutil.copytree(part, Path(folder, part), ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy("pytest.ini", folder)
        target = Path(folder, file)
        source = target.read_text()
        assert source.count(old) == 1, f"mutation '{name}' no longer applies"
        target.write_text(source.replace(old, new))
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "--ignore=tests/test_finetune.py"],
                                cwd=folder, capture_output=True, text=True)
    # Exit code 1 means tests ran and some failed; other codes would be a broken run, not a detection.
    summary = re.sub(r" in .*", "", result.stdout.strip().splitlines()[-1])
    return name, result.returncode == 1, summary


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(run, MUTATIONS.items()))
    for name, caught, summary in results:
        print(f"{'caught' if caught else 'MISSED':7} {name:28} {summary}")
    raise SystemExit(not all(caught for _, caught, _ in results))
