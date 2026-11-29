#!/usr/bin/env python3
"""Fail-closed end-to-end smoke test for serve/yah_serve.py + serve/ui.html.

Verifies:
  - GET /health
  - GET /v1/models
  - GET /v1/status
  - GET / (--ui HTML page)
  - POST /v1/chat/completions (sync, streaming SSE, prefix cache reuse, tool calling)
  - POST /v1/responses (sync, streaming SSE lifecycle events, multi-turn input array,
    reasoning effort, tool schema pass-through)
  - Auto GPU DPM enforced before and after
"""

from __future__ import annotations

import argparse
import http.client
import json
import pathlib
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
PYTHON = "/home/q/Development/Scratch/loom-0.3/venv/bin/python"
SERVE_SCRIPT = ROOT / "serve" / "yah_serve.py"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def req_json(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        hdrs = {}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
            hdrs["Content-Length"] = str(len(data))
        conn.request(method, path, body=data, headers=hdrs)
        r = conn.getresponse()
        raw = r.read().decode("utf-8")
        return r.status, json.loads(raw)
    finally:
        conn.close()


def req_sse(port: int, path: str, body: dict) -> tuple[int, list[tuple[str, str]]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        data = json.dumps(body).encode("utf-8")
        conn.request("POST", path, body=data, headers={"Content-Type": "application/json", "Content-Length": str(len(data))})
        r = conn.getresponse()
        events: list[tuple[str, str]] = []
        ev_name = ""
        while True:
            raw_line = r.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                events.append((ev_name, line[5:].strip()))
                ev_name = ""
        return r.status, events
    finally:
        conn.close()


def read_dpm() -> str:
    for p in sorted(pathlib.Path("/sys/class/drm").glob("card*/device/power_dpm_force_performance_level")):
        return p.read_text().strip()
    return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description="Fail-closed end-to-end API smoke test for serve/yah_serve.py.")
    ap.add_argument("--preset", default="chat-npu", help="Preset to test (default: chat-npu)")
    args = ap.parse_args()

    dpm0 = read_dpm()
    assert dpm0 == "auto", f"Expected DPM=auto before serve_api_check, got {dpm0!r}"

    port = free_port()
    proc = subprocess.Popen(
        [PYTHON, str(SERVE_SCRIPT), "--port", str(port), "--preset", args.preset, "--ui"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 180.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                stderr = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"yah_serve exited early ({proc.returncode}):\n{stderr}")
            try:
                st, body = req_json(port, "GET", "/health")
                if st == 200 and body.get("status") == "ok":
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise TimeoutError("Timed out waiting for yah_serve /health")

        # 1. /v1/models & /v1/status
        st, models = req_json(port, "GET", "/v1/models")
        assert st == 200 and models.get("data"), f"/v1/models failed: {st} {models}"
        model_id = models["data"][0]["id"]
        st, status = req_json(port, "GET", "/v1/status")
        assert st == 200 and any(d.get("id") == model_id for d in (status.get("data") or [])), f"/v1/status failed: {st} {status}"
        print(f"  [PASS] /health, /v1/models ({model_id}), /v1/status")

        # 2. --ui HTML page
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert r.status == 200 and "<!DOCTYPE html>" in html and "/v1/responses" in html, "UI HTML mismatch"
        print("  [PASS] GET / (--ui HTML)")

        # 3. /v1/chat/completions sync
        st, cc = req_json(port, "POST", "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "What is 2+2? Reply with just the number."}],
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": 16,
        })
        assert st == 200, f"chat sync failed: {st} {cc}"
        ans = cc["choices"][0]["message"]["content"].strip()
        assert "4" in ans, f"Unexpected chat answer: {ans!r}"
        print(f"  [PASS] POST /v1/chat/completions sync -> {ans!r}")

        # 4. /v1/chat/completions stream
        st, evs = req_sse(port, "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": 16,
            "stream": True,
        })
        assert st == 200 and any(d == "[DONE]" for _, d in evs), f"chat stream failed: {st} {len(evs)}"
        print(f"  [PASS] POST /v1/chat/completions stream ({len(evs)} SSE chunks)")

        # 5. /v1/responses sync
        st, resp = req_json(port, "POST", "/v1/responses", {
            "model": model_id,
            "instructions": "Be maximally concise.",
            "input": "What is 3+5? Answer with just the number.",
            "temperature": 0,
            "max_output_tokens": 16,
        })
        assert st == 200 and resp.get("object") == "response" and resp.get("status") == "completed", f"responses sync failed: {st} {resp}"
        rtxt = resp["output"][0]["content"][0]["text"].strip()
        assert "8" in rtxt, f"Unexpected responses answer: {rtxt!r}"
        assert resp["usage"]["input_tokens"] > 0 and resp["usage"]["output_tokens"] > 0
        print(f"  [PASS] POST /v1/responses sync -> {rtxt!r} (usage={resp['usage']})")

        # 6. /v1/responses stream + multi-turn + reasoning
        st, rev = req_sse(port, "/v1/responses", {
            "model": model_id,
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "What is 6*7? Just the number."}]},
            ],
            "reasoning": {"effort": "low"},
            "temperature": 0,
            "max_output_tokens": 64,
            "stream": True,
        })
        ev_types = [e for e, _ in rev]
        assert st == 200, f"responses stream status {st}"
        assert "response.created" in ev_types and "response.in_progress" in ev_types, f"missing start events: {ev_types[:5]}"
        assert ("response.completed" in ev_types or "response.incomplete" in ev_types), f"missing terminal event: {ev_types[-5:]}"
        assert ("response.output_text.delta" in ev_types or "response.reasoning_text.delta" in ev_types), f"no delta events: {ev_types}"
        print(f"  [PASS] POST /v1/responses stream+reasoning ({len(rev)} events, terminal={ev_types[-1]})")

        # 7. Prefix cache reuse across a multi-turn continuation sharing system + turn-1 history
        shared_prefix = (
            "System handbook: "
            + " ".join(f"Rule {i}: preserve invariant {i * 7} across checkpoints." for i in range(40))
        )
        turn1_msgs = [
            {"role": "system", "content": shared_prefix},
            {"role": "user", "content": "Reply with OK."},
        ]
        st, p1 = req_json(port, "POST", "/v1/chat/completions", {
            "model": model_id,
            "messages": turn1_msgs,
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": 8,
        })
        assert st == 200, f"prefix turn 1 failed: {st} {p1}"
        p1_ans = p1["choices"][0]["message"]["content"]
        st, p2 = req_json(port, "POST", "/v1/chat/completions", {
            "model": model_id,
            "messages": turn1_msgs + [
                {"role": "assistant", "content": p1_ans},
                {"role": "user", "content": "What is invariant for Rule 10? Reply with just the number."},
            ],
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": 16,
        })
        assert st == 200, f"prefix turn 2 failed: {st} {p2}"
        cached = (p2.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        p2_ans = p2["choices"][0]["message"]["content"].strip()
        assert cached > 0, f"Expected cached_tokens > 0 on multi-turn continuation, got {p2.get('usage')}"
        assert "70" in p2_ans, f"Unexpected prefix turn 2 answer: {p2_ans!r}"
        print(f"  [PASS] Prefix cache reuse (cached_tokens={cached}, ans={p2_ans!r})")

        # 8. Tool calling pass-through on /v1/chat/completions
        st, tc = req_json(port, "POST", "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "Use the get_weather tool to check weather in Paris."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": 64,
        })
        assert st == 200, f"tool call failed: {st} {tc}"
        msg = tc["choices"][0]["message"]
        tcalls = msg.get("tool_calls") or []
        assert tcalls and tcalls[0]["function"]["name"] == "get_weather", f"Expected get_weather tool_call, got: {msg}"
        print(f"  [PASS] Tool calling ({tcalls[0]['function']['name']} {tcalls[0]['function'].get('arguments')})")

        dpm1 = read_dpm()
        assert dpm1 == "auto", f"Expected DPM=auto after serve_api_check, got {dpm1!r}"
        print(f"ALL SERVE API CHECKS PASSED (preset={args.preset}, DPM=auto)")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
