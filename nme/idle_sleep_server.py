"""Thin local OpenAI-compatible HTTP server for the active NME adapter.

Serves a local development workflow on top of ``IdleSleepRunner``'s persisted
adapter store:

  * ``GET  /health``              - liveness + currently served adapter
  * ``GET  /v1/models``           - OpenAI-style model listing
  * ``POST /v1/chat/completions`` - OpenAI-compatible chat completion using the
                                    active adapter (greedy local generation);
                                    optional ``metadata`` with
                                    ``buggy_code`` + ``test_code`` runs real
                                    pytest and logs a verified episode
  * ``POST /v1/repair``           - repair hook: generate a fix, verify it with
                                    real pytest, log (prompt, diff,
                                    verifier_pass) as a SleepEpisode, return
                                    the completion + verifier outcome

Before every request the server re-reads ``AdapterStore.active.json`` and
hot-swaps the backbone to ``adapters/<name>.pt`` when a new adapter was
promoted overnight.  All model calls are serialised with a lock; request and
swap logs are appended as JSONL.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping

from nme.hybrid_bugfix import RealPytestVerifier
from nme.idle_sleep import (
    AdapterStore,
    SleepEpisode,
    _append_jsonl,
    append_episode,
    make_patch_diff,
    new_episode_id,
)

REPAIR_SYSTEM_PROMPT = (
    "You are a careful Python programmer. Reply with only the corrected Python "
    "definitions in a single ```python code block. No explanation, no tests."
)


def build_repair_messages(
    *,
    prompt: str | None = None,
    buggy_code: str | None = None,
    test_code: str | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for the local repair hook."""
    if prompt:
        content = str(prompt)
    elif buggy_code is not None and test_code is not None:
        content = (
            "Fix the bug(s) in this Python module so all tests pass.\n"
            "Return ONLY the repaired definitions (plus any needed imports/constants) "
            "in one ```python code block. Do not include tests and do not explain. "
            "Keep the exact function/class names and signatures.\n\n"
            "Buggy code:\n```python\n"
            + str(buggy_code).strip()
            + "\n```\n\n"
            "Visible tests (these currently fail):\n```python\n"
            + str(test_code).strip()
            + "\n```"
        )
    else:
        raise ValueError("repair needs prompt or both buggy_code and test_code")
    return [
        {"role": "system", "content": REPAIR_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def extract_code_block(text: str) -> str:
    """Return the first fenced python block in ``text`` (or stripped text)."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n?(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[0].strip()
    m = re.search(r"```(?:python|py)?\s*\n?(.*)", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    return text.strip()


def _count_tokens(backbone, text: str) -> int:
    tokenizer = getattr(backbone, "tokenizer", None)
    if tokenizer is not None:
        try:
            ids = tokenizer(str(text), add_special_tokens=False).input_ids
            return int(len(ids))
        except Exception:
            pass
    return max(1, len(str(text)) // 4)


class LocalServingState:
    """Model/adapter/store state shared by HTTP handler instances."""

    def __init__(
        self,
        backbone,
        *,
        store: AdapterStore,
        episodes_path: str | Path,
        model_id: str = "Qwen/Qwen2.5-Coder-14B-Instruct",
        max_new_tokens: int = 512,
        verifier: Any | None = None,
        verifier_timeout: float = 15.0,
        request_log_path: str | Path | None = None,
        swap_log_path: str | Path | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.backbone = backbone
        self.store = store
        self.episodes_path = Path(episodes_path)
        self.model_id = str(model_id)
        self.max_new_tokens = int(max_new_tokens)
        self.verifier = verifier or RealPytestVerifier(timeout=float(verifier_timeout))
        self.request_log_path = (
            Path(request_log_path) if request_log_path is not None
            else store.root / "served_requests.jsonl"
        )
        self.swap_log_path = (
            Path(swap_log_path) if swap_log_path is not None
            else store.root / "adapter_swaps.jsonl"
        )
        self._clock = clock
        self._lock = threading.Lock()
        self._requests = 0
        self._swaps = 0
        self._loaded_name = str(getattr(backbone, "active_adapter_name", "v0") or "v0")
        self._created = int(clock())

    # -- adapter hot-swap ---------------------------------------------------
    def _log_swap(self, record: Mapping[str, Any]) -> None:
        try:
            _append_jsonl(self.swap_log_path, record)
        except Exception:
            pass

    def _log_request(self, record: Mapping[str, Any]) -> None:
        try:
            _append_jsonl(self.request_log_path, record)
        except Exception:
            pass

    def refresh_adapter_locked(self) -> tuple[str, bool, dict[str, Any] | None]:
        """Reload the adapter when active.json points at a new generation."""
        info = self.store.active_info()
        target = str(info["active"]) if info and info.get("active") else "v0"
        current = str(getattr(self.backbone, "active_adapter_name", "") or "")
        if target == self._loaded_name and (current == target or current == ""):
            return target, False, info
        path = self.store.adapter_path(target)
        if not path.exists():
            if target == "v0":
                try:
                    self.backbone.active_adapter_name = "v0"
                except Exception:
                    pass
                self._loaded_name = "v0"
                return "v0", False, info
            raise FileNotFoundError(f"active adapter file missing: {path}")
        state = self.backbone.load_adapter_file(path)
        self.backbone.load_adapter_state(state, activate_name=target)
        self._loaded_name = target
        self._swaps += 1
        generation = int(info.get("generation", 0)) if info else 0
        self._log_swap(
            {
                "timestamp": float(self._clock()),
                "active_adapter": target,
                "generation": generation,
                "swap_index": int(self._swaps),
            }
        )
        return target, True, info

    # -- generation -----------------------------------------------------------
    def generate_messages(
        self, messages: list[dict[str, str]], max_tokens: int | None = None
    ) -> dict[str, Any]:
        """Format ``messages`` with the chat template and generate greedily."""
        prompt_text = self.backbone.format_prompt(messages)
        limit = self.max_new_tokens if max_tokens is None else max(1, int(max_tokens))
        with self._lock:
            active_name, swapped, info = self.refresh_adapter_locked()
            t0 = self._clock()
            outputs = self.backbone.generate(
                [prompt_text],
                max_new_tokens=int(limit),
                batch_size=1,
                stop_on_code_block=True,
            )
            if isinstance(outputs, str):
                outputs = [outputs]
            text = str(outputs[0]) if outputs else ""
            generation = float(self._clock() - t0)
            self._requests += 1
        return {
            "prompt": prompt_text,
            "text": text,
            "active_adapter": active_name,
            "swapped": bool(swapped),
            "generation": int(info.get("generation", 0)) if info else 0,
            "generation_seconds": generation,
            "request_index": int(self._requests),
        }

    # -- verification + episode logging --------------------------------------
    def verify_and_log(
        self,
        *,
        prompt_text: str,
        completion_text: str,
        buggy_code: str,
        test_code: str,
        task_id: str = "local-repair",
        stage: int = 0,
        source: str = "served_repair",
        metadata: Mapping[str, Any] | None = None,
        active_adapter: str = "v0",
    ) -> dict[str, Any]:
        """Run real pytest on the generated code and log the outcome episode."""
        code = extract_code_block(completion_text)
        result = self.verifier.verify(code, str(test_code))
        episode_id = new_episode_id(str(task_id))
        diff = make_patch_diff(str(buggy_code), code) if str(buggy_code) else ""
        meta = dict(metadata or {})
        meta.update(
            {
                "active_adapter": str(active_adapter),
                "verifier_returncode": int(getattr(result, "returncode", -1)),
                "served": True,
            }
        )
        logged = False
        if prompt_text.strip() and str(completion_text).strip():
            ep = SleepEpisode(
                episode_id=episode_id,
                task_id=str(task_id),
                stage=int(stage),
                prompt=prompt_text,
                completion=str(completion_text).strip(),
                diff=diff,
                verifier_pass=bool(result.passed),
                verifier_score=float(getattr(result, "score", 1.0 if result.passed else 0.0)),
                verifier_tests_passed=int(getattr(result, "tests_passed", 0)),
                verifier_tests_total=int(getattr(result, "tests_total", 0)),
                source=str(source),
                metadata=meta,
            )
            append_episode(self.episodes_path, ep)
            logged = True
        return {
            "code": code,
            "verifier": {
                "passed": bool(result.passed),
                "score": float(getattr(result, "score", 1.0 if result.passed else 0.0)),
                "tests_passed": int(getattr(result, "tests_passed", 0)),
                "tests_total": int(getattr(result, "tests_total", 0)),
                "returncode": int(getattr(result, "returncode", -1)),
                "timed_out": bool(getattr(result, "timed_out", False)),
            },
            "episode_id": episode_id if logged else None,
            "logged_episode": bool(logged),
            "diff": diff,
        }

    # -- endpoint handlers ----------------------------------------------------
    def _safe_refresh(self) -> tuple[str, dict[str, Any] | None, str | None]:
        """Refresh the active adapter if possible; report instead of raising."""
        try:
            with self._lock:
                self.refresh_adapter_locked()
        except Exception as exc:
            return self._loaded_name, self.store.active_info(), repr(exc)
        return self._loaded_name, self.store.active_info(), None

    def health(self) -> dict[str, Any]:
        active, info, error = self._safe_refresh()
        out = {
            "status": "ok" if error is None else "degraded",
            "model": self.model_id,
            "active_adapter": active,
            "active_pointer": info,
            "requests_served": int(self._requests),
            "adapter_swaps": int(self._swaps),
        }
        if error is not None:
            out["error"] = error
        return out

    def models(self) -> dict[str, Any]:
        active, info, _error = self._safe_refresh()
        return {
            "object": "list",
            "data": [
                {
                    "id": self.model_id,
                    "object": "model",
                    "created": self._created,
                    "owned_by": "nme-local",
                    "active_adapter": active,
                    "generation": int(info.get("generation", 0)) if info else 0,
                }
            ],
        }

    def chat_completions(self, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return 400, {"error": {"message": "'messages' must be a non-empty list", "type": "invalid_request_error"}}
        clean_messages: list[dict[str, str]] = []
        for msg in messages:
            if not isinstance(msg, Mapping) or "role" not in msg or "content" not in msg:
                return 400, {"error": {"message": "each message needs 'role' and 'content'", "type": "invalid_request_error"}}
            clean_messages.append({"role": str(msg["role"]), "content": str(msg["content"])})
        max_tokens = body.get("max_tokens", body.get("max_completion_tokens"))
        gen = self.generate_messages(clean_messages, max_tokens=max_tokens)
        text = gen["text"]
        metadata = body.get("metadata") if isinstance(body.get("metadata"), Mapping) else {}
        verifier_payload = None
        episode_id = None
        if isinstance(metadata, Mapping) and "buggy_code" in metadata and "test_code" in metadata:
            vl = self.verify_and_log(
                prompt_text=gen["prompt"],
                completion_text=text,
                buggy_code=str(metadata.get("buggy_code") or ""),
                test_code=str(metadata.get("test_code") or ""),
                task_id=str(metadata.get("task_id") or "chat-repair"),
                stage=int(metadata.get("stage", 0) or 0),
                source=str(metadata.get("source") or "served_chat_repair"),
                metadata={"via": "chat_completions"},
                active_adapter=gen["active_adapter"],
            )
            verifier_payload = vl["verifier"]
            episode_id = vl["episode_id"]
        usage = {
            "prompt_tokens": _count_tokens(self.backbone, gen["prompt"]),
            "completion_tokens": _count_tokens(self.backbone, text),
            "total_tokens": _count_tokens(self.backbone, gen["prompt"]) + _count_tokens(self.backbone, text),
        }
        self._log_request(
            {
                "timestamp": float(self._clock()),
                "endpoint": "/v1/chat/completions",
                "active_adapter": gen["active_adapter"],
                "generation": int(gen["generation"]),
                "swapped": bool(gen["swapped"]),
                "prompt_chars": len(gen["prompt"]),
                "completion_chars": len(text),
                "verifier_pass": None if verifier_payload is None else verifier_payload["passed"],
                "episode_id": episode_id,
                "prompt_sha256": hashlib.sha256(gen["prompt"].encode()).hexdigest()[:16],
            }
        )
        response: dict[str, Any] = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(self._clock()),
            "model": self.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage,
            "nme": {
                "active_adapter": gen["active_adapter"],
                "generation": int(gen["generation"]),
                "swapped": bool(gen["swapped"]),
                "generation_seconds": float(gen["generation_seconds"]),
                "episode_id": episode_id,
                "verifier": verifier_payload,
            },
        }
        return 200, response

    def repair(self, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        buggy_code = body.get("buggy_code")
        test_code = body.get("test_code")
        if buggy_code is None or test_code is None:
            return 400, {"error": {"message": "'buggy_code' and 'test_code' are required", "type": "invalid_request_error"}}
        try:
            if isinstance(body.get("messages"), list) and body.get("messages"):
                messages = [
                    {"role": str(m["role"]), "content": str(m["content"])}
                    for m in body["messages"]
                ]
            else:
                messages = build_repair_messages(
                    prompt=body.get("prompt"),
                    buggy_code=str(buggy_code),
                    test_code=str(test_code),
                )
        except Exception as exc:
            return 400, {"error": {"message": str(exc), "type": "invalid_request_error"}}
        max_tokens = body.get("max_tokens", body.get("max_completion_tokens"))
        gen = self.generate_messages(messages, max_tokens=max_tokens)
        task_id = str(body.get("task_id") or "local-repair")
        stage = int(body.get("stage", 0) or 0)
        source = str(body.get("source") or "served_repair")
        metadata = body.get("metadata") if isinstance(body.get("metadata"), Mapping) else {}
        vl = self.verify_and_log(
            prompt_text=gen["prompt"],
            completion_text=gen["text"],
            buggy_code=str(buggy_code),
            test_code=str(test_code),
            task_id=task_id,
            stage=stage,
            source=source,
            metadata=metadata,
            active_adapter=gen["active_adapter"],
        )
        self._log_request(
            {
                "timestamp": float(self._clock()),
                "endpoint": "/v1/repair",
                "active_adapter": gen["active_adapter"],
                "generation": int(gen["generation"]),
                "swapped": bool(gen["swapped"]),
                "task_id": task_id,
                "stage": stage,
                "verifier_pass": vl["verifier"]["passed"],
                "episode_id": vl["episode_id"],
                "prompt_chars": len(gen["prompt"]),
                "completion_chars": len(gen["text"]),
            }
        )
        return 200, {
            "object": "nme.repair",
            "id": f"repair-{uuid.uuid4().hex[:24]}",
            "created": int(self._clock()),
            "model": self.model_id,
            "completion": gen["text"],
            "code": vl["code"],
            "verifier": vl["verifier"],
            "episode_id": vl["episode_id"],
            "logged_episode": vl["logged_episode"],
            "episodes_path": str(self.episodes_path),
            "nme": {
                "active_adapter": gen["active_adapter"],
                "generation": int(gen["generation"]),
                "swapped": bool(gen["swapped"]),
                "generation_seconds": float(gen["generation_seconds"]),
            },
        }


def make_handler(state: LocalServingState):
    class Handler(BaseHTTPRequestHandler):
        server_version = "NMEIdleServer/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:  # keep stdout quiet
            return None

        def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
            data = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> tuple[dict[str, Any] | None, str | None]:
            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                return None, "invalid Content-Length"
            raw = self.rfile.read(length) if length > 0 else b""
            if not raw:
                return {}, None
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                return None, f"invalid JSON: {exc}"
            if not isinstance(body, dict):
                return None, "JSON body must be an object"
            return body, None

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                if path == "/health":
                    self._send_json(200, state.health())
                elif path == "/v1/models":
                    self._send_json(200, state.models())
                else:
                    self._send_json(404, {"error": {"message": f"unknown path: {path}", "type": "not_found"}})
            except Exception as exc:
                self._send_json(500, {"error": {"message": repr(exc), "type": "server_error"}})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            body, err = self._read_json()
            if err is not None or body is None:
                self._send_json(400, {"error": {"message": str(err), "type": "invalid_request_error"}})
                return
            try:
                if path == "/v1/chat/completions":
                    status, payload = state.chat_completions(body)
                elif path == "/v1/repair":
                    status, payload = state.repair(body)
                else:
                    status, payload = 404, {"error": {"message": f"unknown path: {path}", "type": "not_found"}}
            except Exception as exc:
                status, payload = 500, {"error": {"message": repr(exc), "type": "server_error"}}
            self._send_json(status, payload)

    return Handler


def create_server(
    state: LocalServingState, *, host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    """Build a ThreadingHTTPServer bound to ``host:port`` (port 0 = ephemeral)."""
    return ThreadingHTTPServer((str(host), int(port)), make_handler(state))
