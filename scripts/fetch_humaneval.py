#!/usr/bin/env python3
"""Fetch the HumanEval problems (MIT licensed) for the coding retention probe.

Downloads ``HumanEval.jsonl.gz`` from the public openai/human-eval repository
to ``data/humaneval/HumanEval.jsonl.gz`` and verifies a pinned sha256.  The
script is idempotent: a file that already has the pinned digest is left alone,
and a file with any other digest is replaced (the download is verified before
it is moved into place, so a bad download never overwrites a good file).

``data/`` is git-ignored; nothing in the test suite needs this file.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HUMANEVAL_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)
HUMANEVAL_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
DEFAULT_PATH = ROOT / "data" / "humaneval" / "HumanEval.jsonl.gz"
# Generic client name only: no personal or project details in the request.
USER_AGENT = "python-urllib"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=float(timeout)) as response:
        return response.read()


def fetch_humaneval(
    dest: str | Path = DEFAULT_PATH,
    *,
    url: str = HUMANEVAL_URL,
    sha256: str = HUMANEVAL_SHA256,
    timeout: float = 60.0,
    downloader=None,
) -> dict:
    """Ensure ``dest`` holds the pinned HumanEval archive; return what happened.

    ``downloader(url, timeout) -> bytes`` is injectable for tests.
    """
    dest = Path(dest)
    if dest.exists() and sha256_file(dest) == sha256:
        return {"path": str(dest), "sha256": sha256, "downloaded": False}
    data = (downloader or _download)(url, timeout)
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise RuntimeError(
            f"sha256 mismatch for {url}: expected {sha256}, got {got}; not writing {dest}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return {"path": str(dest), "sha256": got, "downloaded": True, "bytes": len(data)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    try:
        info = fetch_humaneval(args.out, timeout=float(args.timeout))
    except Exception as exc:
        raise SystemExit(f"fetch failed: {exc}")
    state = "downloaded" if info["downloaded"] else "already present"
    print(f"{info['path']} ({state}, sha256 {info['sha256']})")


if __name__ == "__main__":
    sys.exit(main())
