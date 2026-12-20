"""Run the local Ollama + Compose stack on Docker Desktop, using synthetic data."""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MODEL = "llama3.1:8b"
PROJECT = "agentdesk_local_llama"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "stop", "rebuild"), default="start", nargs="?")
    parser.add_argument("--port", type=int, default=8004)
    parser.add_argument("--assets", type=Path, help="Optional platform-specific wheels and BGE model for offline builds")
    args = parser.parse_args()
    env_file = ROOT / ".env.ollama"
    env = dict(os.environ, AGENTDESK_ENV_FILE=str(env_file), AGENTDESK_PORT=str(args.port))
    compose = ["docker", "compose", "-p", PROJECT]

    def run(*command):
        subprocess.run(command, cwd=ROOT, env=env, check=True)

    if args.action == "stop":
        if env_file.exists():
            run(*compose, "stop")
        return
    try:
        with urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as response:
            models = json.load(response)["models"]
    except (URLError, TimeoutError) as exc:
        raise SystemExit("Start Ollama on this Mac, then try again.") from exc
    if not any(m["name"] == MODEL for m in models):
        raise SystemExit(f"Install the local model with ollama pull {MODEL} first.")
    if not env_file.exists():
        with open(env_file, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as out:
            out.write(
                "AGENT_MODE=live\nLLM_BASE_URL=http://host.docker.internal:11434/v1\nLLM_API_KEY=ollama\n"
                f"LLM_MODEL={MODEL}\nJUDGE_MODEL=qwen2.5:3b\nMAX_TOOL_ROUNDS=4\n"
                "WEB_SEARCH_PROVIDER=wikipedia\nAGENTDESK_NOW=2026-11-20T09:00:00\n"
                f"AUTH_SECRET={secrets.token_hex(32)}\nSERVICE_TOKEN={secrets.token_hex(32)}\n"
            )
    if args.assets:
        run("docker", "build", "--build-arg", "INSTALL=offline", "--build-context",
            "assets=" + str(args.assets.resolve()), "-t", PROJECT + "-app", ".")
    elif args.action == "rebuild":
        run(*compose, "build", "app")
    run(*compose, "up", "-d")
    url = f"http://127.0.0.1:{args.port}"
    for _ in range(180):
        try:
            with urlopen(url + "/health", timeout=2) as response:
                health = json.load(response)
            if health.get("model") == MODEL and not health.get("demo"):
                print(f"AgentDesk is ready at {url} with {MODEL}.")
                print("Use synthetic orders only. Explicit web searches go to Wikipedia.")
                print("Customer 13 uses demo-customer. The supervisor login is supervisor / demo-supervisor.")
                print("Run python -m scripts.local_stack stop to stop the containers and preserve orders.")
                return
        except (URLError, TimeoutError, ConnectionError, ValueError):
            pass
        time.sleep(1)
    raise SystemExit(f"API did not become ready. Inspect docker compose -p {PROJECT} logs app with the same env file.")


if __name__ == "__main__":
    main()
