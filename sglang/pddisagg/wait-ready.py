#!/usr/bin/env python3
"""Wait for an HTTP readiness endpoint. Does not import engine/model code."""
import argparse
import time
import urllib.error
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("url")
parser.add_argument("--timeout", type=float, default=7200)
args = parser.parse_args()
deadline = time.monotonic() + args.timeout
last_error = "not checked"
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(args.url, timeout=min(30, max(0.1, deadline - time.monotonic()))) as response:
            response.read()
            print(f"Ready: {args.url}")
            raise SystemExit(0)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        last_error = str(error)
        time.sleep(min(5, max(0, deadline - time.monotonic())))
raise SystemExit(f"Readiness timeout: {args.url}: {last_error}")
