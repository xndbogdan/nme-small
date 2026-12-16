#!/usr/bin/env python3
"""Local OpenAI-compatible server for the active idle-sleep adapter.

Loads the frozen 4-bit backbone once, serves `/v1/models`,
`/v1/chat/completions` (plus `/health`) and the `/v1/repair` hook, and
hot-swaps to any adapter promoted by the idle sleep runner (reads
``AdapterStore.active.json`` before every request).

Example:
  # 1) start the server (loads the model once; serves active adapter)
  python scripts/idle_sleep_server.py --state-dir results/idle_sleep/state \
      --episodes results/idle_sleep/episodes.jsonl --port 8765

  # 2) use it from any OpenAI-compatible client
  curl -s http://127.0.0.1:8765/v1/models
  curl -s http://127.0.0.1:8765/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model": "nme-qwen", "messages": [{"role": "user", "content": "Say hi"}]}'

  # 3) local dev repair hook: real pytest outcome is logged as a sleep episode
  curl -s http://127.0.0.1:8765/v1/repair -H 'Content-Type: application/json' \
    -d '{"buggy_code": "def add(a, b):\\n    return a - b\\n",
         "test_code": "from solution import add\\ndef test_add():\\n    assert add(1, 2) == 3\\n",
         "task_id": "local-add", "stage": 0}'
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.idle_sleep import AdapterStore  # noqa: E402
from nme.idle_sleep_server import LocalServingState, create_server  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument("--target-modules", default=",".join(TARGET_MODULES))
    parser.add_argument("--adapter-rank", type=int, default=4)
    parser.add_argument("--adapter-alpha", type=float, default=8.0)
    parser.add_argument("--max-seq-len", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--verifier-timeout", type=float, default=15.0)
    parser.add_argument("--state-dir", default=str(ROOT / "results" / "idle_sleep" / "state"))
    parser.add_argument("--episodes", default=str(ROOT / "results" / "idle_sleep" / "episodes.jsonl"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    target_modules = tuple(
        name.strip() for name in str(args.target_modules).split(",") if name.strip()
    )
    cfg = HybridBackboneConfig(
        model_id=args.model_id,
        load_in_4bit=True,
        local_files_only=bool(args.local_files_only),
        compute_dtype="float16",
        adapter_rank=int(args.adapter_rank),
        adapter_alpha=float(args.adapter_alpha),
        target_modules=target_modules,
        max_seq_len=int(args.max_seq_len),
        gradient_checkpointing=True,
    )
    print(f"loading {args.model_id} for local serving ...", file=sys.stderr, flush=True)
    backbone = HybridLlmBackbone.load(cfg)
    store = AdapterStore(args.state_dir)
    state = LocalServingState(
        backbone,
        store=store,
        episodes_path=args.episodes,
        model_id=args.model_id,
        max_new_tokens=int(args.max_new_tokens),
        verifier=RealPytestVerifier(timeout=float(args.verifier_timeout)),
    )
    try:
        with state._lock:
            active, swapped, info = state.refresh_adapter_locked()
        print(
            f"serving active adapter {active!r} (generation {state.health().get('active_pointer') or 0}); "
            f"api base: http://{args.host}:{args.port}/v1",
            file=sys.stderr,
            flush=True,
        )
    except Exception as exc:
        print(f"warning: could not preload active adapter: {exc!r}", file=sys.stderr, flush=True)
    server = create_server(state, host=args.host, port=args.port)
    print(
        f"endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/repair | "
        f"state={store.root} episodes={args.episodes}",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
