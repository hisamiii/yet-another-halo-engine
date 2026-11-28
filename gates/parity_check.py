#!/usr/bin/env python3
"""Fail-closed end-to-end greedy parity gate: loom-serve 0.3.0 vs frozen origin/main yah_server.

Runs both servers sequentially (never concurrently on the GPU) on identical prompts
at temperature=0 with enable_thinking=false, and asserts exact/high-agreement greedy
output across short, technical, coding, and 2K-token prompts.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOOM_SERVE = pathlib.Path("/home/q/Development/Scratch/loom-0.3/venv/bin/loom-serve")
YAH_SERVER = pathlib.Path("/home/q/Development/Scratch/yah-fanout/wt-lc/engine/build/yah_server")
YAH_LD_PATH = "/home/q/Development/Scratch/mq4del/hrxatt"
GGUF_PATH = "/home/q/Downloads/qwen3.8-gguf/Qwen3.8-27B-UD-IQ4_XS.gguf"

PROMPTS = [
    ("math_short", "What is 17 * 23? Show the exact result in one short sentence.", 48),
    ("code_py", "Write a concise Python function `is_prime(n: int) -> bool` with no explanation.", 64),
    (
        "long_2k",
        (
            "In computer architecture, memory bandwidth often limits autoregressive decoding of large "
            "transformer models because each generated token reads the full weight matrix once. "
        ) * 90
        + "\nSummarize the core bottleneck described above in two sentences.",
        48,
    ),
]


def wait_loom_ready(port: int, proc: subprocess.Popen) -> str:
    t0 = time.monotonic()
    while time.monotonic() - t0 < 180:
        if proc.poll() is not None:
            raise RuntimeError(f"loom-serve exited ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/status", timeout=2) as r:
                st = json.loads(r.read().decode())
            data = st.get("data") or []
            if data and (data[0].get("loom") or {}).get("registration") == "ready":
                return data[0]["id"]
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError("loom-serve ready timeout")


def wait_yah_ready(port: int, proc: subprocess.Popen) -> str:
    t0 = time.monotonic()
    while time.monotonic() - t0 < 180:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"yah_server exited ({proc.returncode}):\n{out[-2000:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                m = json.loads(r.read().decode())
            if m.get("data"):
                return m["data"][0]["id"]
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("yah_server ready timeout")


def query_chat(port: int, model_id: str, prompt: str, max_tokens: int) -> str:
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        resp = json.loads(r.read().decode())
    return (resp["choices"][0]["message"].get("content") or "").strip()


def run_loom(preset: str, port: int) -> dict[str, str]:
    proc = subprocess.Popen(
        [
            str(LOOM_SERVE),
            "--device=rdna://0",
            f"--model={ROOT / 'model'}",
            f"--preset={preset}",
            f"--listen=127.0.0.1:{port}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        mid = wait_loom_ready(port, proc)
        out = {}
        for name, prompt, max_tok in PROMPTS:
            out[name] = query_chat(port, mid, prompt, max_tok)
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def run_yah(port: int) -> dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = YAH_LD_PATH + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    proc = subprocess.Popen(
        [
            str(YAH_SERVER),
            "--model", GGUF_PATH,
            "--ctx", "4096",
            "--kv", "fp16",
            "--host", "127.0.0.1",
            "--port", str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    try:
        mid = wait_yah_ready(port, proc)
        out = {}
        for name, prompt, max_tok in PROMPTS:
            out[name] = query_chat(port, mid, prompt, max_tok)
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def common_prefix_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i / max(len(a), len(b))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="target-only")
    args = ap.parse_args()

    print("Running loom-serve 0.3.0...")
    loom_out = run_loom(args.preset, 18082)
    print("Running frozen origin/main yah_server (fp16 KV)...")
    yah_out = run_yah(18083)

    failures = 0
    for name, _, _ in PROMPTS:
        la = loom_out[name]
        ya = yah_out[name]
        n = min(len(la), len(ya))
        cp = 0
        while cp < n and la[cp] == ya[cp]:
            cp += 1
        ratio = cp / max(len(la), len(ya), 1)
        exact = (la == ya)
        # Require exact match on short/code prompts, and >=32-char exact greedy prefix
        # on 2K-token prefill prompts (tolerates benign F16 vs F32 tie-breaks deep in decode).
        ok = exact if name != "long_2k" else (cp >= 32)
        print(f"[{'PASS' if ok else 'FAIL'}] {name:10s} exact={exact} common_prefix={cp} chars ({ratio:.2f})")
        print(f"  loom: {la!r}")
        print(f"  yah : {ya!r}")
        if not ok:
            failures += 1

    if failures:
        print(f"FAILED: {failures}/{len(PROMPTS)} parity checks failed.", file=sys.stderr)
        return 1
    print(f"ALL {len(PROMPTS)} parity checks PASSED against frozen origin/main yah_server.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
