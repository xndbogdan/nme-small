"""Tests for the local OpenAI-compatible idle-sleep server."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from nme.idle_sleep import AdapterStore, read_episodes
from nme.idle_sleep_server import (
    LocalServingState,
    build_repair_messages,
    create_server,
    extract_code_block,
)


class _TokenView(list):
    pass


class _FakeTokenizer:
    eos_token = "<eos>"

    def __call__(self, text, add_special_tokens=False):
        ids = _TokenView(range(max(1, len(str(text).split()))))
        return SimpleNamespace(input_ids=ids)


class FakeBackbone:
    """Duck-typed backbone whose output/adapter name follow loaded files."""

    def __init__(self):
        self.active_adapter_name = "v0"
        self.tokenizer = _FakeTokenizer()
        self.default_output = "default-output"
        self.pending: list[str] = []
        self.generate_calls: list[list[str]] = []

    def format_prompt(self, messages, add_generation_prompt=True):
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def generate(self, prompts, *, max_new_tokens=160, batch_size=4, stop_on_code_block=False):
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        self.generate_calls.append(prompts)
        out = self.pending.pop(0) if self.pending else self.default_output
        return [out for _ in prompts]

    def load_adapter_file(self, path):
        return SimpleNamespace(**json.loads(Path(path).read_text()))

    def load_adapter_state(self, state, *, activate_name=None):
        self.active_adapter_name = str(activate_name or getattr(state, "name", "v0"))
        self.default_output = str(getattr(state, "output", self.default_output))


def _write_adapter(store: AdapterStore, name: str, output: str) -> None:
    store.adapter_path(name).write_text(json.dumps({"name": name, "output": output}))


def _http(port: int, method: str, path: str, body=None, raw: bytes | None = None):
    data = raw if raw is not None else (
        json.dumps(body).encode("utf-8") if body is not None else None
    )
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _start(tmp_path: Path, *, state: LocalServingState | None = None, fake: FakeBackbone | None = None):
    fake = fake or FakeBackbone()
    store = AdapterStore(tmp_path / "state")
    episodes = tmp_path / "episodes.jsonl"
    state = state or LocalServingState(
        fake, store=store, episodes_path=episodes, model_id="nme-test", max_new_tokens=64
    )
    server = create_server(state, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, port, state, fake, store, episodes


def _stop(server, thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=3)


def test_server_chat_models_health_and_hot_swap(tmp_path) -> None:
    fake = FakeBackbone()
    store = AdapterStore(tmp_path / "state")
    _write_adapter(store, "v1", "answer-from-v1")
    _write_adapter(store, "v2", "answer-from-v2")
    store.set_active("v1", generation=1, metadata={"action": "tune"})
    server, thread, port, state, fake, store, episodes = _start(tmp_path, fake=fake)
    try:
        status, health = _http(port, "GET", "/health")
        assert status == 200
        assert health["status"] == "ok" and health["active_adapter"] == "v1"
        assert health["active_pointer"]["generation"] == 1
        assert health["adapter_swaps"] == 1  # hot-swapped from v0 to v1 on health check

        status, models = _http(port, "GET", "/v1/models")
        assert status == 200 and models["object"] == "list"
        assert models["data"][0]["id"] == "nme-test"
        assert models["data"][0]["active_adapter"] == "v1"
        assert models["data"][0]["generation"] == 1

        body = {"model": "nme-test", "messages": [{"role": "user", "content": "hello there"}], "max_tokens": 32}
        status, chat = _http(port, "POST", "/v1/chat/completions", body)
        assert status == 200
        assert chat["object"] == "chat.completion" and chat["model"] == "nme-test"
        assert chat["choices"][0]["message"] == {"role": "assistant", "content": "answer-from-v1"}
        assert chat["choices"][0]["finish_reason"] == "stop"
        assert chat["usage"]["prompt_tokens"] >= 1 and chat["usage"]["completion_tokens"] >= 1
        assert chat["nme"]["active_adapter"] == "v1" and chat["nme"]["swapped"] is False
        assert chat["nme"]["verifier"] is None and chat["nme"]["episode_id"] is None
        assert fake.generate_calls[-1][0].startswith("user: hello there")

        # Promote v2 on disk while the server is running: next request hot-swaps.
        store.set_active("v2", generation=2, metadata={"action": "tune"})
        status, chat2 = _http(port, "POST", "/v1/chat/completions", body)
        assert status == 200
        assert chat2["choices"][0]["message"]["content"] == "answer-from-v2"
        assert chat2["nme"]["active_adapter"] == "v2" and chat2["nme"]["swapped"] is True
        assert chat2["nme"]["generation"] == 2

        swaps = (store.root / "adapter_swaps.jsonl").read_text().splitlines()
        assert [json.loads(line)["active_adapter"] for line in swaps] == ["v1", "v2"]
        reqs = (store.root / "served_requests.jsonl").read_text().splitlines()
        parsed = [json.loads(line) for line in reqs]
        assert [r["active_adapter"] for r in parsed] == ["v1", "v2"]
        assert all(r["endpoint"] == "/v1/chat/completions" for r in parsed)
        assert parsed[0]["completion_chars"] == len("answer-from-v1")
        assert not episodes.exists()  # plain chat does not log episodes
    finally:
        _stop(server, thread)


def test_server_repair_endpoint_logs_real_pytest_outcomes(tmp_path) -> None:
    fake = FakeBackbone()
    fake.pending = [
        "```python\ndef add(a, b):\n    return a + b\n```",
        "```python\ndef add(a, b):\n    return a * b\n```",
    ]
    server, thread, port, state, fake, store, episodes = _start(tmp_path, fake=fake)
    body = {
        "buggy_code": "def add(a, b):\n    return a - b\n",
        "test_code": "from solution import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        "task_id": "local-add",
        "stage": 1,
        "source": "unit-test",
    }
    try:
        status, ok = _http(port, "POST", "/v1/repair", body)
        assert status == 200 and ok["object"] == "nme.repair"
        assert ok["verifier"]["passed"] is True
        assert ok["verifier"]["tests_passed"] == 1 and ok["verifier"]["tests_total"] == 1
        assert ok["logged_episode"] is True and ok["episode_id"]
        assert "return a + b" in ok["code"]
        assert ok["nme"]["active_adapter"] == "v0"
        assert ok["episodes_path"] == str(episodes)

        status, bad = _http(port, "POST", "/v1/repair", body)
        assert status == 200
        assert bad["verifier"]["passed"] is False and bad["logged_episode"] is True
        assert bad["verifier"]["tests_passed"] == 0 and bad["verifier"]["tests_total"] == 1

        eps = read_episodes(episodes)
        assert len(eps) == 2
        first, second = eps
        assert first.verified is True and first.verifier_pass is True
        assert first.task_id == "local-add" and first.stage == 1 and first.source == "unit-test"
        assert first.verifier_tests_passed == 1 and first.verifier_tests_total == 1
        assert "Buggy code:" in first.prompt and "Visible tests" in first.prompt
        assert first.prompt.startswith("system: ")
        assert first.completion.startswith("```python\ndef add")
        assert "-    return a - b" in first.diff and "+    return a + b" in first.diff
        assert "--- a/solution.py" in first.diff and "+++ b/solution.py" in first.diff
        assert first.metadata.get("served") is True
        assert second.verified is False and second.verifier_pass is False
        assert second.verifier_tests_passed == 0 and second.verifier_tests_total == 1
        assert "+    return a * b" in second.diff

        # OpenAI chat endpoint with repair metadata also verifies and logs.
        fake.pending.append("```python\ndef add(a, b):\n    return a + b\n```")
        chat_body = {
            "model": "nme-test",
            "messages": [{"role": "user", "content": "fix add"}],
            "metadata": {
                "buggy_code": body["buggy_code"],
                "test_code": body["test_code"],
                "task_id": "chat-add",
                "stage": 0,
            },
        }
        status, chat = _http(port, "POST", "/v1/chat/completions", chat_body)
        assert status == 200
        assert chat["nme"]["verifier"]["passed"] is True
        assert chat["nme"]["episode_id"] is not None
        eps = read_episodes(episodes)
        assert len(eps) == 3 and eps[2].task_id == "chat-add" and eps[2].verified is True

        # Plain chat afterwards does not add an episode.
        fake.pending.append("plain answer")
        status, chat2 = _http(
            port, "POST", "/v1/chat/completions",
            {"model": "nme-test", "messages": [{"role": "user", "content": "just chat"}]},
        )
        assert status == 200 and chat2["nme"]["verifier"] is None
        assert len(read_episodes(episodes)) == 3
        reqs = [json.loads(line) for line in (store.root / "served_requests.jsonl").read_text().splitlines()]
        assert [r["endpoint"] for r in reqs] == ["/v1/repair", "/v1/repair", "/v1/chat/completions", "/v1/chat/completions"]
        assert [r["verifier_pass"] for r in reqs] == [True, False, True, None]
    finally:
        _stop(server, thread)


def test_server_errors_and_helpers(tmp_path) -> None:
    assert extract_code_block("```python\nx = 1\n```\ntail") == "x = 1"
    assert extract_code_block("plain") == "plain"
    msgs = build_repair_messages(buggy_code="def f():\n    return 0", test_code="def test_f():\n    assert False")
    assert msgs[0]["role"] == "system" and "Buggy code" in msgs[1]["content"]
    assert build_repair_messages(prompt="do it")[1]["content"] == "do it"

    server, thread, port, state, fake, store, episodes = _start(tmp_path)
    try:
        status, out = _http(port, "GET", "/nope")
        assert status == 404 and "unknown path" in out["error"]["message"]
        status, out = _http(port, "POST", "/v1/chat/completions", {})
        assert status == 400 and "messages" in out["error"]["message"]
        status, out = _http(port, "POST", "/v1/chat/completions", raw=b"{bad json")
        assert status == 400 and "invalid JSON" in out["error"]["message"]
        status, out = _http(port, "POST", "/v1/chat/completions", {"messages": [{"role": "user"}]})
        assert status == 400 and "role" in out["error"]["message"]
        status, out = _http(port, "POST", "/v1/repair", {"buggy_code": "x = 1"})
        assert status == 400 and "test_code" in out["error"]["message"]

        # Active pointer to a missing adapter file: chat fails cleanly, health degraded.
        store.set_active("v9", generation=9)
        status, out = _http(
            port, "POST", "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 500 and "active adapter file missing" in out["error"]["message"]
        status, health = _http(port, "GET", "/health")
        assert status == 200 and health["status"] == "degraded"
        assert "active adapter file missing" in health["error"]
    finally:
        _stop(server, thread)
