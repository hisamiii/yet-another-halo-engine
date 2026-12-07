#!/usr/bin/env python3
"""YAH Loom 0.3 server launcher and HTTP gateway.

Supervises upstream `loom-serve` on an internal loopback port and exposes:
  - POST /v1/chat/completions  (streaming & non-streaming proxy to loom-serve)
  - POST /v1/responses         (OpenAI Responses API translated over loom-serve)
  - GET  /v1/models            (proxy to loom-serve)
  - GET  /v1/status            (proxy to loom-serve)
  - GET  /health               (readiness probe)
  - GET  /                     (optional web chat UI when --ui is enabled)

Stdlib-only, zero external runtime dependencies.
"""

from __future__ import annotations

import argparse
import http.client
import http.server
import json
import os
import pathlib
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MODEL_JSON = ROOT / "model" / "model.json"
DEFAULT_DEVICES_NPU = ROOT / "model" / "devices-npu.json"
DEFAULT_UI_HTML = pathlib.Path(__file__).resolve().parent / "ui.html"
_PATCHED_LOOM_SERVE = pathlib.Path("/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools/loom-serve/loom-serve")
DEFAULT_LOOM_SERVE = _PATCHED_LOOM_SERVE if _PATCHED_LOOM_SERVE.exists() else pathlib.Path("/home/q/Development/Scratch/loom-0.3/venv/bin/loom-serve")


def rand_id(prefix: str) -> str:
    return prefix + secrets.token_hex(16)


def error_body(message: str, err_type: str = "invalid_request_error", param: str | None = None, code: str | None = None) -> dict[str, Any]:
    return {"error": {"message": message, "type": err_type, "param": param, "code": code}}


def extract_text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                kind = p.get("type", "")
                if kind in ("input_text", "output_text", "text", ""):
                    text = p.get("text")
                    if isinstance(text, str):
                        parts.append(text)
        return "".join(parts)
    raise ValueError("Content must be a string or an array of text parts.")


def translate_responses_to_chat(body: dict[str, Any], default_model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate an OpenAI /v1/responses request into a /v1/chat/completions payload."""
    if "input" not in body or body["input"] is None:
        raise ValueError("'input' is required.")

    messages: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions:
        messages.append({"role": "system", "content": instructions})

    inp = body["input"]
    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
    elif isinstance(inp, list) and len(inp) > 0:
        pending_reasoning = ""
        for i, item in enumerate(inp):
            if not isinstance(item, dict):
                raise ValueError(f"input[{i}] must be an object.")
            kind = item.get("type") or "message"
            if kind == "reasoning":
                parts = item.get("content") or item.get("summary") or []
                if isinstance(parts, list):
                    for part in parts:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            pending_reasoning += part["text"]
                continue
            if kind == "function_call":
                name = item.get("name")
                if not isinstance(name, str) or not name:
                    raise ValueError(f"input[{i}].name is required for function_call.")
                call_id = item.get("call_id") or rand_id("call_")
                args_str = item.get("arguments", "{}")
                if not isinstance(args_str, str):
                    args_str = json.dumps(args_str)
                tc = {"id": call_id, "type": "function", "function": {"name": name, "arguments": args_str}}
                if messages and messages[-1].get("role") == "assistant":
                    messages[-1].setdefault("tool_calls", []).append(tc)
                else:
                    msg: dict[str, Any] = {"role": "assistant", "content": "", "tool_calls": [tc]}
                    if pending_reasoning:
                        msg["reasoning_content"] = pending_reasoning
                        pending_reasoning = ""
                    messages.append(msg)
                continue
            if kind == "function_call_output":
                out = extract_text_content(item.get("output", ""))
                tool_msg: dict[str, Any] = {"role": "tool", "content": out}
                if isinstance(item.get("call_id"), str):
                    tool_msg["tool_call_id"] = item["call_id"]
                messages.append(tool_msg)
                continue
            if kind != "message":
                raise ValueError(f"Unsupported input[{i}].type '{kind}'.")
            role = item.get("role")
            if role not in ("user", "assistant", "system", "developer"):
                raise ValueError(f"Unsupported role '{role}' in input[{i}].")
            if role == "developer":
                role = "system"
            text = extract_text_content(item.get("content"))
            msg = {"role": role, "content": text}
            if role == "assistant" and pending_reasoning:
                msg["reasoning_content"] = pending_reasoning
                pending_reasoning = ""
            messages.append(msg)
    else:
        raise ValueError("'input' must be a string or non-empty array.")

    chat_req: dict[str, Any] = {
        "model": body.get("model") or default_model,
        "messages": messages,
        "stream": bool(body.get("stream", False)),
    }
    if chat_req["stream"]:
        chat_req["stream_options"] = {"include_usage": True}

    if body.get("max_output_tokens") is not None:
        chat_req["max_tokens"] = int(body["max_output_tokens"])
    elif body.get("max_tokens") is not None:
        chat_req["max_tokens"] = int(body["max_tokens"])

    if body.get("temperature") is not None:
        chat_req["temperature"] = float(body["temperature"])
    if body.get("top_p") is not None:
        chat_req["top_p"] = float(body["top_p"])
    if body.get("seed") is not None:
        chat_req["seed"] = int(body["seed"])

    reasoning_cfg = body.get("reasoning")
    enable_thinking = False
    if isinstance(reasoning_cfg, dict):
        effort = str(reasoning_cfg.get("effort", "")).lower()
        enable_thinking = effort not in ("", "none", "minimal")
    elif body.get("enable_thinking") is not None:
        enable_thinking = bool(body["enable_thinking"])
    chat_req["enable_thinking"] = enable_thinking

    # Translate Responses-format tools into Chat Completions function tools.
    tools_in = body.get("tools")
    if isinstance(tools_in, list) and tools_in:
        chat_tools = []
        for t in tools_in:
            if not isinstance(t, dict):
                continue
            if t.get("type") == "function" and "function" in t:
                chat_tools.append(t)
            elif t.get("type") == "function" and "name" in t:
                fn: dict[str, Any] = {"name": t["name"]}
                if "description" in t:
                    fn["description"] = t["description"]
                if "parameters" in t:
                    fn["parameters"] = t["parameters"]
                chat_tools.append({"type": "function", "function": fn})
        if chat_tools:
            chat_req["tools"] = chat_tools

    meta = {
        "model": chat_req["model"],
        "instructions": instructions,
        "temperature": body.get("temperature"),
        "top_p": body.get("top_p"),
        "max_output_tokens": body.get("max_output_tokens"),
        "reasoning": reasoning_cfg,
        "tools": tools_in or [],
        "metadata": body.get("metadata") or {},
    }
    return chat_req, meta


def make_response_object(
    resp_id: str,
    created_at: int,
    status: str,
    meta: dict[str, Any],
    output: list[dict[str, Any]],
    usage: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "instructions": meta.get("instructions"),
        "max_output_tokens": meta.get("max_output_tokens"),
        "model": meta.get("model"),
        "output": output,
        "parallel_tool_calls": True,
        "temperature": meta.get("temperature"),
        "top_p": meta.get("top_p"),
        "tools": meta.get("tools", []),
        "tool_choice": "auto",
        "reasoning": meta.get("reasoning"),
        "usage": usage,
        "metadata": meta.get("metadata", {}),
    }


def make_usage(chat_usage: dict[str, Any] | None) -> dict[str, Any]:
    u = chat_usage or {}
    pt = int(u.get("prompt_tokens", 0))
    ct = int(u.get("completion_tokens", 0))
    details = u.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens", 0))
    return {
        "input_tokens": pt,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": ct,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": pt + ct,
    }


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class GatewayConfig:
    def __init__(self, backend_host: str, backend_port: int, enable_ui: bool, ui_html: bytes, default_model: str):
        self.backend_host = backend_host
        self.backend_port = backend_port
        self.enable_ui = enable_ui
        self.ui_html = ui_html
        self.default_model = default_model


class GatewayHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    cfg: GatewayConfig

    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep stdout clean; emit concise request line to stderr only on errors.
        pass

    def send_json(self, status: int, obj: Any) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/health":
            try:
                conn = http.client.HTTPConnection(self.cfg.backend_host, self.cfg.backend_port, timeout=5)
                conn.request("GET", "/v1/status")
                r = conn.getresponse()
                r.read()
                conn.close()
                self.send_json(200 if r.status == 200 else 503, {"status": "ok" if r.status == 200 else "loading"})
            except Exception as e:
                self.send_json(503, {"status": "unavailable", "error": str(e)})
            return

        if path in ("/", "/index.html") and self.cfg.enable_ui:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(self.cfg.ui_html)))
            self.end_headers()
            self.wfile.write(self.cfg.ui_html)
            return

        if path in ("/v1/models", "/v1/status"):
            self.proxy_request("GET", self.path, b"")
            return

        self.send_json(404, error_body("Not found.", "invalid_request_error", None, "not_found"))

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0"))
        body_bytes = self.rfile.read(length) if length > 0 else b""

        if path == "/v1/chat/completions":
            self.proxy_request("POST", self.path, body_bytes)
            return

        if path == "/v1/responses":
            self.handle_responses(body_bytes)
            return

        self.send_json(404, error_body("Not found.", "invalid_request_error", None, "not_found"))

    def proxy_request(self, method: str, path: str, body: bytes) -> None:
        conn = http.client.HTTPConnection(self.cfg.backend_host, self.cfg.backend_port, timeout=600)
        try:
            hdrs = {"Accept": self.headers.get("Accept", "*/*")}
            if body:
                hdrs["Content-Type"] = self.headers.get("Content-Type", "application/json")
                hdrs["Content-Length"] = str(len(body))
            conn.request(method, path, body=body if body else None, headers=hdrs)
            resp = conn.getresponse()
            ctype = resp.getheader("Content-Type", "application/json")
            is_sse = "text/event-stream" in ctype.lower()

            self.send_response(resp.status)
            self.send_header("Content-Type", ctype)
            self.send_header("Access-Control-Allow-Origin", "*")
            if is_sse:
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
                self.close_connection = True
            else:
                data = resp.read()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        except BrokenPipeError:
            pass
        except Exception as e:
            self.send_json(502, error_body(f"Backend error: {e}", "server_error", None, "backend_error"))
        finally:
            conn.close()

    def handle_responses(self, body_bytes: bytes) -> None:
        try:
            req_json = json.loads(body_bytes.decode("utf-8"))
            if not isinstance(req_json, dict):
                raise ValueError("Request body must be a JSON object.")
            chat_req, meta = translate_responses_to_chat(req_json, self.cfg.default_model)
        except Exception as e:
            self.send_json(400, error_body(str(e), "invalid_request_error"))
            return

        if not chat_req["stream"]:
            self.handle_responses_sync(chat_req, meta)
        else:
            self.handle_responses_stream(chat_req, meta)

    def handle_responses_sync(self, chat_req: dict[str, Any], meta: dict[str, Any]) -> None:
        conn = http.client.HTTPConnection(self.cfg.backend_host, self.cfg.backend_port, timeout=600)
        try:
            payload = json.dumps(chat_req).encode("utf-8")
            conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                self.send_response(resp.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            data = json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        finish_reason = choice.get("finish_reason") or "stop"
        reasoning_text = msg.get("reasoning_content") or ""
        answer_text = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []

        output: list[dict[str, Any]] = []
        if reasoning_text:
            output.append({
                "id": rand_id("rs_"),
                "type": "reasoning",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": reasoning_text}],
            })
        if answer_text or not tool_calls:
            output.append({
                "id": rand_id("msg_"),
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": answer_text, "annotations": []}],
            })
        for tc in tool_calls:
            fn = tc.get("function") or {}
            output.append({
                "id": rand_id("fc_"),
                "type": "function_call",
                "status": "completed",
                "call_id": tc.get("id") or rand_id("call_"),
                "name": fn.get("name", ""),
                "arguments": fn.get("arguments", "{}"),
            })

        status = "incomplete" if (finish_reason == "length" and not tool_calls) else "completed"
        resp_obj = make_response_object(
            rand_id("resp_"), int(time.time()), status, meta, output, make_usage(data.get("usage"))
        )
        self.send_json(200, resp_obj)

    def handle_responses_stream(self, chat_req: dict[str, Any], meta: dict[str, Any]) -> None:
        conn = http.client.HTTPConnection(self.cfg.backend_host, self.cfg.backend_port, timeout=600)
        try:
            payload = json.dumps(chat_req).encode("utf-8")
            conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raw = resp.read()
                self.send_response(resp.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            resp_id = rand_id("resp_")
            rs_id = rand_id("rs_")
            msg_id = rand_id("msg_")
            created_at = int(time.time())
            seq = 0

            def emit(ev_type: str, fields: dict[str, Any]) -> None:
                nonlocal seq
                ev = {"type": ev_type, "sequence_number": seq}
                ev.update(fields)
                seq += 1
                self.wfile.write(f"event: {ev_type}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()

            emit("response.created", {"response": make_response_object(resp_id, created_at, "in_progress", meta, [], None)})
            emit("response.in_progress", {"response": make_response_object(resp_id, created_at, "in_progress", meta, [], None)})

            rs_open = False
            rs_idx = -1
            rs_text = ""
            msg_open = False
            msg_idx = -1
            msg_text = ""
            next_idx = 0
            output_items: list[dict[str, Any]] = []
            tool_accum: dict[int, dict[str, Any]] = {}
            finish_reason = "stop"
            final_usage: dict[str, Any] | None = None

            def open_rs() -> None:
                nonlocal rs_open, rs_idx, next_idx
                rs_idx = next_idx
                next_idx += 1
                rs_open = True
                emit("response.output_item.added", {
                    "output_index": rs_idx,
                    "item": {"id": rs_id, "type": "reasoning", "summary": [], "content": []},
                })
                emit("response.content_part.added", {
                    "item_id": rs_id, "output_index": rs_idx, "content_index": 0,
                    "part": {"type": "reasoning_text", "text": ""},
                })

            def close_rs() -> None:
                nonlocal rs_open
                if not rs_open:
                    return
                rs_open = False
                part = {"type": "reasoning_text", "text": rs_text}
                item = {"id": rs_id, "type": "reasoning", "summary": [], "content": [part]}
                emit("response.reasoning_text.done", {"item_id": rs_id, "output_index": rs_idx, "content_index": 0, "text": rs_text})
                emit("response.content_part.done", {"item_id": rs_id, "output_index": rs_idx, "content_index": 0, "part": part})
                emit("response.output_item.done", {"output_index": rs_idx, "item": item})
                output_items.append(item)

            def open_msg() -> None:
                nonlocal msg_open, msg_idx, next_idx
                msg_idx = next_idx
                next_idx += 1
                msg_open = True
                emit("response.output_item.added", {
                    "output_index": msg_idx,
                    "item": {"id": msg_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []},
                })
                emit("response.content_part.added", {
                    "item_id": msg_id, "output_index": msg_idx, "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                })

            def close_msg() -> None:
                nonlocal msg_open
                if not msg_open:
                    return
                msg_open = False
                part = {"type": "output_text", "text": msg_text, "annotations": []}
                item = {"id": msg_id, "type": "message", "status": "completed", "role": "assistant", "content": [part]}
                emit("response.output_text.done", {"item_id": msg_id, "output_index": msg_idx, "content_index": 0, "text": msg_text})
                emit("response.content_part.done", {"item_id": msg_id, "output_index": msg_idx, "content_index": 0, "part": part})
                emit("response.output_item.done", {"output_index": msg_idx, "item": item})
                output_items.append(item)

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    final_usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}

                r_delta = delta.get("reasoning_content")
                if r_delta:
                    if not rs_open:
                        open_rs()
                    rs_text += r_delta
                    emit("response.reasoning_text.delta", {
                        "item_id": rs_id, "output_index": rs_idx, "content_index": 0, "delta": r_delta,
                    })

                c_delta = delta.get("content")
                if c_delta:
                    if rs_open:
                        close_rs()
                    if not msg_open:
                        open_msg()
                    msg_text += c_delta
                    emit("response.output_text.delta", {
                        "item_id": msg_id, "output_index": msg_idx, "content_index": 0, "delta": c_delta, "logprobs": [],
                    })

                t_deltas = delta.get("tool_calls") or []
                for td in t_deltas:
                    ti = int(td.get("index", 0))
                    entry = tool_accum.setdefault(ti, {"id": rand_id("fc_"), "call_id": td.get("id") or rand_id("call_"), "name": "", "arguments": ""})
                    if td.get("id"):
                        entry["call_id"] = td["id"]
                    fn = td.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["arguments"] += fn["arguments"]

            if rs_open:
                close_rs()
            if msg_open:
                close_msg()
            for ti in sorted(tool_accum.keys()):
                tc = tool_accum[ti]
                idx = next_idx
                next_idx += 1
                item_in = {"id": tc["id"], "type": "function_call", "status": "in_progress", "call_id": tc["call_id"], "name": tc["name"], "arguments": ""}
                item_done = {"id": tc["id"], "type": "function_call", "status": "completed", "call_id": tc["call_id"], "name": tc["name"], "arguments": tc["arguments"] or "{}"}
                emit("response.output_item.added", {"output_index": idx, "item": item_in})
                emit("response.function_call_arguments.delta", {"item_id": tc["id"], "output_index": idx, "delta": item_done["arguments"]})
                emit("response.function_call_arguments.done", {"item_id": tc["id"], "output_index": idx, "arguments": item_done["arguments"]})
                emit("response.output_item.done", {"output_index": idx, "item": item_done})
                output_items.append(item_done)

            status = "incomplete" if (finish_reason == "length" and not tool_accum) else "completed"
            final_resp = make_response_object(resp_id, created_at, status, meta, output_items, make_usage(final_usage))
            emit(f"response.{status}", {"response": final_resp})
        except BrokenPipeError:
            pass
        finally:
            conn.close()


def wait_backend_ready(host: str, port: int, proc: subprocess.Popen[bytes], timeout_s: float = 180.0) -> str:
    url = f"http://{host}:{port}/v1/status"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"loom-serve exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                st = json.loads(r.read().decode("utf-8"))
            data = st.get("data") or []
            if data:
                lm = data[0].get("loom") or {}
                reg = lm.get("registration")
                phase = (lm.get("status") or {}).get("phase")
                if reg == "failed" or phase == "failed":
                    raise RuntimeError(f"Model registration failed: {json.dumps(lm)[:1000]}")
                if reg == "ready" or phase == "ready":
                    return data[0]["id"]
        except RuntimeError:
            raise
        except (urllib.error.URLError, OSError, json.JSONDecodeError):
            pass
        time.sleep(0.25)
    raise TimeoutError("Timed out waiting for loom-serve readiness")


def main() -> int:
    ap = argparse.ArgumentParser(description="YAH Loom 0.3 server with /v1/responses and optional --ui web chat.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--device", default="rdna://0?completion_spin_ns=50000")
    ap.add_argument("--devices", type=pathlib.Path, default=None, help="Multi-device JSON (auto-selected when --npu or *-npu preset)")
    ap.add_argument("--npu", action="store_true", help="Enable hybrid GPU+NPU FFN prefill (auto-selects -npu preset and devices-npu.json)")
    ap.add_argument("--model", type=pathlib.Path, default=DEFAULT_MODEL_JSON)
    ap.add_argument("--preset", default="chat", help="Model preset in model.json (chat, target-only, chat-npu, target-only-npu, ...)")
    ap.add_argument("--ui", action="store_true", help="Serve the built-in web chat UI at /")
    ap.add_argument("--loom-serve", type=pathlib.Path, default=DEFAULT_LOOM_SERVE)
    ap.add_argument("--backend-port", type=int, default=0, help="Internal loom-serve port (0 = auto)")
    ap.add_argument("--memory-bytes", default="", help="Optional elastic memory budget passed to loom-serve")
    args = ap.parse_args()

    preset = args.preset
    if args.npu and not preset.endswith("-npu"):
        preset = preset + "-npu"
    use_npu = args.npu or preset.endswith("-npu") or args.devices is not None

    loom_bin = str(args.loom_serve if args.loom_serve.exists() else (shutil.which("loom-serve") or args.loom_serve))
    bport = args.backend_port or pick_free_port()
    ui_html = DEFAULT_UI_HTML.read_bytes() if (args.ui and DEFAULT_UI_HTML.exists()) else b"<h1>UI missing</h1>"

    tmp_deploy: pathlib.Path | None = None
    if use_npu:
        devices_path = args.devices or DEFAULT_DEVICES_NPU
        model_card = args.model / "model.json" if args.model.is_dir() else args.model
        deploy_doc = {
            "name": "Qwen/Qwen3.8-27B-UD-IQ4_XS",
            "device": "gpu",
            "pool": "gpu_fast",
            "model": {
                "path": str(model_card.resolve()),
                "preset": preset,
            },
            "definition": {"kind": "text"},
        }
        fd, tmp_name = tempfile.mkstemp(prefix="yah_deploy_", suffix=".json")
        os.close(fd)
        tmp_deploy = pathlib.Path(tmp_name)
        tmp_deploy.write_text(json.dumps(deploy_doc, indent=2))
        cmd = [
            loom_bin,
            f"--devices={devices_path}",
            f"--model={tmp_deploy}",
            f"--listen=127.0.0.1:{bport}",
        ]
    else:
        cmd = [
            loom_bin,
            f"--device={args.device}",
            f"--model={args.model}",
            f"--preset={preset}",
            f"--listen=127.0.0.1:{bport}",
        ]
        if args.memory_bytes:
            cmd.append(f"--memory_bytes={args.memory_bytes}")

    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=sys.stderr)
    try:
        model_id = wait_backend_ready("127.0.0.1", bport, proc)
        cfg = GatewayConfig("127.0.0.1", bport, args.ui, ui_html, model_id)

        class BoundHandler(GatewayHandler):
            pass

        BoundHandler.cfg = cfg

        httpd = http.server.ThreadingHTTPServer((args.host, args.port), BoundHandler)

        def _stop(_sig: int, _frame: Any) -> None:
            threading.Thread(target=httpd.shutdown, daemon=True).start()

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)

        ui_note = f" | UI: http://{args.host}:{args.port}/" if args.ui else ""
        print(
            f"yah_serve: ready: {model_id} (preset={preset}) on http://{args.host}:{args.port}{ui_note}",
            file=sys.stderr,
            flush=True,
        )
        httpd.serve_forever()
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        if tmp_deploy is not None:
            try:
                tmp_deploy.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
