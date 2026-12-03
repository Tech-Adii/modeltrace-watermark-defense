"""Lightweight launcher checks; never starts training or loads model weights."""

import argparse
import json
import os
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(check_ports=False):
    configured = os.getenv("WATERMARK_DEMO_MANIFEST")
    paths = [Path(configured)] if configured else list((ROOT / "results" / "watermark_demos").glob("*/demo.json"))
    if not paths:
        raise ValueError("No prepared demo. Set WATERMARK_DEMO_MANIFEST to an authorized local manifest.")
    path = max(paths, key=lambda item: item.stat().st_mtime)
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data["checkpoints"].values():
        if not Path(row["path"]).is_file():
            raise ValueError(f"Missing checkpoint: {row['path']}")
    if not (Path(data["source_run_dir"]) / "private" / "key.json").is_file():
        raise ValueError("The registered private image key is missing")
    if check_ports:
        for port in (8010, 8504):
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    raise ValueError(f"Port {port} is already in use. Close the earlier watermark demo windows first.")
    print(f"Demo ready: {data['demo_id']}")
    print("Primary demo: use Run watermark check to compare three saved models.")
    print("Optional demos: photo uploads and the live API traffic alert.")


def wait_for(url):
    for _ in range(60):
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                body = response.read().decode("utf-8")
            if url.endswith("/health") and "_stcore" not in url:
                data = json.loads(body)
                if data.get("status") != "ok":
                    raise ValueError(f"The API could not load its models: {data.get('detail')}")
            print(f"Ready: {url}")
            return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.5)
    raise ValueError(f"Service did not become ready: {url}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-url")
    parser.add_argument("--check-ports", action="store_true")
    args = parser.parse_args()
    try:
        wait_for(args.wait_url) if args.wait_url else check(args.check_ports)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
