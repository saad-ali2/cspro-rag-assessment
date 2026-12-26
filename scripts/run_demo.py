"""Start everything for a local demo: keys, service, sample data and the browser UI.

    python scripts/run_demo.py
"""
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
PORT = os.environ.get("RAG_PORT", "8000")
BASE = f"http://127.0.0.1:{PORT}"


def wait_until_up(server: subprocess.Popen) -> dict:
    for _ in range(60):
        if server.poll() is not None:
            raise SystemExit(f"The service stopped at startup. Is port {PORT} already in use?")
        try:
            return httpx.get(f"{BASE}/health", timeout=5, trust_env=False).json()
        except httpx.HTTPError:
            time.sleep(0.5)
    raise SystemExit("The service did not start within 30 seconds.")


if __name__ == "__main__":
    os.chdir(ROOT)
    if not (Path("var/principals.json").exists() and Path("var/demo_keys.env").exists()):
        subprocess.run([sys.executable, "scripts/create_demo_keys.py"], check=True)
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:create_app", "--factory", "--port", PORT])
    try:
        health = wait_until_up(server)
        if not health["model_runtime"]:
            raise SystemExit("Ollama is not running. Install it from https://ollama.com/download, start it, and try again.")
        if health["missing_models"]:
            raise SystemExit("Missing models. Run:\n" + "\n".join(f"  ollama pull {m}" for m in health["missing_models"]))
        subprocess.run([sys.executable, "scripts/seed.py"], check=True, env=os.environ | {"RAG_BASE_URL": BASE})
        url = f"{BASE}/#" + "&".join(Path("var/demo_keys.env").read_text().split())
        print(f"\nOpen this link (it signs you in as the demo users):\n{url}\n\nPress Ctrl+C to stop.\n", flush=True)
        webbrowser.open(url)
        server.wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.terminate()
        server.wait()
