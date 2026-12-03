"""Read-only launcher checks for completed ordinary-query response-watermark runs."""

import argparse
import json
import os
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def latest_run():
    configured = os.getenv("DAWN_DEMO_RUN")
    if configured:
        return Path(configured).resolve()
    candidates = list((ROOT / "results" / "dawn_runs").glob("*/metrics.json"))
    if not candidates:
        raise ValueError("No prepared API watermark run. Set DAWN_DEMO_RUN to an authorized local run directory.")
    return max(candidates, key=lambda path: path.stat().st_mtime).parent


def check(ports=False):
    directory = latest_run()
    data = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    for path in [Path(data["source_checkpoint"]), *[Path(row["checkpoint_path"]) for row in data["copied_models"]],
                 directory / "private" / "policy.json", directory / "private" / "verification_key.json"]:
        if not path.is_file():
            raise ValueError(f"Missing demo artifact: {path}")
    if ports:
        for port in (8012, 8506):
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    raise ValueError(f"Port {port} is already occupied. Close the earlier API-watermark demo windows.")
    print(f"Ready: {data['run_id']}")
    print(f"Ordinary query images only; marked responses: {data['actual_marked_query_responses']}/5000.")


def wait(url):
    for _ in range(60):
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                body = response.read().decode("utf-8")
            if url.endswith("/health") and "_stcore" not in url:
                status = json.loads(body)
                if status.get("status") != "ok":
                    raise ValueError(status.get("detail") or "Models unavailable")
            print(f"Ready: {url}")
            return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.5)
    raise ValueError(f"Service did not start: {url}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-ports", action="store_true")
    parser.add_argument("--wait-url")
    args = parser.parse_args()
    try:
        wait(args.wait_url) if args.wait_url else check(args.check_ports)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
