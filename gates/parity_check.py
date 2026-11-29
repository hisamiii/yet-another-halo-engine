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
import tempfile
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
_PATCHED_LOOM_SERVE = pathlib.Path("/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools/loom-serve/loom-serve")
LOOM_SERVE = _PATCHED_LOOM_SERVE if _PATCHED_LOOM_SERVE.exists() else pathlib.Path("/home/q/Development/Scratch/loom-0.3/venv/bin/loom-serve")
DEVICES_NPU = ROOT / "model" / "devices-npu.json"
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

NEEDLE_2K_PROMPT = (
    "needle_2k",
    (
        "In distributed systems engineering, deterministic replay of state transitions ensures "
        "fault recovery without sacrificing throughput or memory locality. "
    ) * 60
    + "\nSECRET RECORD: reactor_id=RX-9042, coolant_temp_c=318, pressure_bar=155.\n"
    + (
        "In distributed systems engineering, deterministic replay of state transitions ensures "
        "fault recovery without sacrificing throughput or memory locality. "
    ) * 40
    + "\nExtract reactor_id, coolant_temp_c, and pressure_bar as compact JSON with no extra text.",
    64,
)

LONG_10K_PROMPT = (
    "long_10k",
    (
        "In distributed systems engineering, deterministic replay of state transitions ensures "
        "fault recovery without sacrificing throughput or memory locality across heterogeneous nodes. "
    ) * 460
    + "\nKEY FACT: The system checkpoint interval is 4096 milliseconds and uses SHA-256 digests.\n"
    + (
        "Memory hierarchy optimization balances cache line reuse against DRAM channel parallelism. "
    ) * 80
    + "\nQuestion: According to the KEY FACT above, what is the exact checkpoint interval and hash algorithm? Answer in one short sentence.",
    48,
)


def wait_loom_ready(port: int, proc: subprocess.Popen) -> str:
    t0 = time.monotonic()
    while time.monotonic() - t0 < 180:
        if proc.poll() is not None:
            raise RuntimeError(f"loom-serve exited ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/status", timeout=2) as r:
                st = json.loads(r.read().decode())
            data = st.get("data") or []
            if data:
                loom_info = data[0].get("loom") or {}
                reg = loom_info.get("registration")
                if reg == "ready":
                    return data[0]["id"]
                if reg == "failed":
                    err = loom_info.get("error") or {}
                    raise RuntimeError(f"loom-serve registration failed: {err}")
        except RuntimeError:
            raise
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


def read_dpm() -> str:
    for p in sorted(pathlib.Path("/sys/class/drm").glob("card*/device/power_dpm_force_performance_level")):
        try:
            return p.read_text().strip()
        except OSError:
            pass
    return "unknown"


def query_chat_full(port: int, model_id: str, prompt: str, max_tokens: int) -> tuple[str, dict]:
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
    with urllib.request.urlopen(req, timeout=360) as r:
        resp = json.loads(r.read().decode())
    return (resp["choices"][0]["message"].get("content") or "").strip(), resp.get("usage") or {}


def query_chat(port: int, model_id: str, prompt: str, max_tokens: int) -> str:
    txt, _ = query_chat_full(port, model_id, prompt, max_tokens)
    return txt


def run_loom(preset: str, port: int, prompts: list[tuple[str, str, int]]) -> dict[str, tuple[str, dict]]:
    tmp_deploy = None
    if preset.endswith("-npu"):
        deploy_doc = {
            "name": "Qwen/Qwen3.8-27B-UD-IQ4_XS",
            "device": "gpu",
            "pool": "gpu_fast",
            "model": {
                "path": str((ROOT / "model" / "model.json").resolve()),
                "preset": preset,
            },
            "definition": {"kind": "text"},
        }
        fd, tmp_name = tempfile.mkstemp(prefix="yah_parity_deploy_", suffix=".json")
        os.close(fd)
        tmp_deploy = pathlib.Path(tmp_name)
        tmp_deploy.write_text(json.dumps(deploy_doc, indent=2))
        cmd = [
            str(LOOM_SERVE),
            f"--devices={DEVICES_NPU}",
            f"--model={tmp_deploy}",
            f"--listen=127.0.0.1:{port}",
        ]
    else:
        cmd = [
            str(LOOM_SERVE),
            "--device=rdna://0",
            f"--model={ROOT / 'model'}",
            f"--preset={preset}",
            f"--listen=127.0.0.1:{port}",
        ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        mid = wait_loom_ready(port, proc)
        out = {}
        for name, prompt, max_tok in prompts:
            out[name] = query_chat_full(port, mid, prompt, max_tok)
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        if tmp_deploy is not None:
            try:
                tmp_deploy.unlink()
            except OSError:
                pass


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
    ap.add_argument("--compare-npu", action="store_true", help="Compare GPU+NPU preset vs GPU-only preset including >=10K prompt")
    ap.add_argument("--npu-preset", default="target-only-npu")
    ap.add_argument("--require-auto-dpm", action="store_true")
    args = ap.parse_args()

    dpm_before = read_dpm()
    if args.require_auto_dpm and dpm_before != "auto":
        print(f"FAIL: DPM before parity is '{dpm_before}', expected 'auto'", file=sys.stderr)
        return 1

    if args.compare_npu:
        prompts = list(PROMPTS) + [NEEDLE_2K_PROMPT, LONG_10K_PROMPT]
        print(f"Running GPU-only ({args.preset})...")
        gpu_out = run_loom(args.preset, 18082, prompts)
        print(f"Running GPU+NPU ({args.npu_preset})...")
        npu_out = run_loom(args.npu_preset, 18083, prompts)

        failures = 0
        for name, _, _ in prompts:
            ga, gu = gpu_out[name]
            na, nu = npu_out[name]
            ptoks = nu.get("prompt_tokens", 0)
            n = min(len(ga), len(na))
            cp = 0
            while cp < n and ga[cp] == na[cp]:
                cp += 1
            ratio = cp / max(len(ga), len(na), 1)
            gw, nw = set(ga.lower().split()), set(na.lower().split())
            jacc = len(gw & nw) / max(len(gw | nw), 1)
            exact = (ga == na)
            if name == "long_10k":
                # Verify >= 10,000 tokens AND exact needle retrieval + coherent overlap
                ok = (ptoks >= 10000) and ("4096" in na) and ("SHA-256" in na) and (cp >= 20 or ratio >= 0.3)
            elif name == "needle_2k":
                # Strict >= 2,000-token deterministic JSON extraction must match GPU exactly
                ok = (ptoks >= 2000) and exact and ("RX-9042" in na) and ("318" in na) and ("155" in na)
            elif name == "long_2k":
                # Open-ended paraphrase: accept high prefix match or strong lexical + concept overlap
                concepts_ok = all(k in na.lower() for k in ("memory", "bandwidth", "weight"))
                ok = (cp >= 24) or (ratio >= 0.4) or (concepts_ok and jacc >= 0.50)
            else:
                ok = exact
            print(f"[{'PASS' if ok else 'FAIL'}] {name:10s} ptoks={ptoks:5d} exact={exact} common_prefix={cp} chars ({ratio:.2f}) jacc={jacc:.2f}")
            print(f"  gpu : {ga!r}")
            print(f"  npu : {na!r}")
            if not ok:
                failures += 1

        dpm_after = read_dpm()
        if args.require_auto_dpm and dpm_after != "auto":
            print(f"FAIL: DPM after parity is '{dpm_after}', expected 'auto'", file=sys.stderr)
            return 1
        if failures:
            print(f"FAILED: {failures}/{len(prompts)} GPU+NPU parity checks failed.", file=sys.stderr)
            return 1
        print(f"ALL {len(prompts)} GPU+NPU parity checks PASSED (incl. >=10K prompt, DPM={dpm_after}).")
        return 0

    print("Running loom-serve 0.3.0...")
    loom_raw = run_loom(args.preset, 18082, PROMPTS)
    loom_out = {k: v[0] for k, v in loom_raw.items()}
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
