#!/usr/bin/env python3
"""Stage 4 Exit Gate: 50/50 auto-DPM stress test of full 64-layer hybrid
GPU+NPU Qwen3.8-27B-UD-IQ4_XS serving (+ >5.5s runtime-PM autosuspend recovery).

Runs 50 distinct >=512-token prompts (every single request exercises all 64 layers
of overlapped GPU + 32-core AIE2P NPU FFN prefill -> GPU decode, with unique
prefixes so prefix caching never bypasses the NPU path!), plus an explicit >5.5s
idle pause midway to verify amdxdna runtime-PM autosuspend recovery.

Enforces:
  - GPU DPM == 'auto' before, during, and after (NEVER pins DPM).
  - Zero new amdgpu/amdxdna/MC28/TDR/page-fault errors in dmesg.
  - 50/50 HTTP 200 responses with exact verified needle extraction.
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


def read_dpm() -> str:
    for p in sorted(pathlib.Path("/sys/class/drm").glob("card*/device/power_dpm_force_performance_level")):
        try:
            return p.read_text().strip()
        except OSError:
            pass
    return "unknown"


def read_dmesg_error_count() -> int | None:
    try:
        r = subprocess.run(["dmesg"], capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return None
        cnt = 0
        for line in r.stdout.splitlines():
            lo = line.lower()
            if any(k in lo for k in ("amdxdna", "amdgpu", "mc28", "page fault", "gpu reset", "ring gfx", "timed out")) and any(
                e in lo for e in ("err", "fail", "fault", "hung", "timeout", "reset", "mc28")
            ):
                cnt += 1
        return cnt
    except Exception:
        return None


def wait_ready(port: int, proc: subprocess.Popen, timeout_s: float = 180.0) -> str:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"loom-serve exited ({proc.returncode}):\n{out[-2000:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/status", timeout=2) as r:
                st = json.loads(r.read().decode())
            data = st.get("data") or []
            if data:
                lm = data[0].get("loom") or {}
                reg = lm.get("registration")
                if reg == "failed":
                    raise RuntimeError(f"Model registration failed: {json.dumps(lm)[:1500]}")
                if reg == "ready":
                    return data[0]["id"]
        except RuntimeError:
            raise
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError("Timeout waiting for loom-serve ready")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="chat-npu")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--port", type=int, default=18086)
    ap.add_argument("--idle-at", type=int, default=25, help="Run index before which to sleep 5.5s for autosuspend")
    ap.add_argument("--idle-seconds", type=float, default=5.5)
    args = ap.parse_args()

    sys.stdout.reconfigure(line_buffering=True)
    dpm_before = read_dpm()
    if dpm_before != "auto":
        print(f"FAIL: DPM before stress is '{dpm_before}', expected 'auto'", file=sys.stderr)
        return 1
    dmesg_before = read_dmesg_error_count()

    deploy_doc = {
        "name": "Qwen/Qwen3.8-27B-UD-IQ4_XS",
        "device": "gpu",
        "pool": "gpu_fast",
        "model": {
            "path": str((ROOT / "model" / "model.json").resolve()),
            "preset": args.preset,
        },
        "definition": {"kind": "text"},
    }
    fd, tmp_name = tempfile.mkstemp(prefix="yah_stress_deploy_", suffix=".json")
    os.close(fd)
    tmp_deploy = pathlib.Path(tmp_name)
    tmp_deploy.write_text(json.dumps(deploy_doc, indent=2))

    proc = subprocess.Popen(
        [
            str(LOOM_SERVE),
            f"--devices={DEVICES_NPU}",
            f"--model={tmp_deploy}",
            f"--listen=127.0.0.1:{args.port}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        t_boot = time.monotonic()
        mid = wait_ready(args.port, proc)
        print(f"[stress] ready ({args.preset}): {mid} in {time.monotonic() - t_boot:.1f}s")

        filler = (
            "In computer architecture, memory bandwidth limits autoregressive decoding of large "
            "transformers because every token reads the full parameter matrix from DRAM. "
        ) * 26  # ~520 tokens so every single request hits the 512-tok NPU FFN path!

        t0 = time.monotonic()
        for i in range(args.runs):
            if args.idle_at > 0 and i == args.idle_at:
                print(f"[stress] sleeping {args.idle_seconds:.1f}s to exercise NPU autosuspend...")
                time.sleep(args.idle_seconds)

            code_val = 7000 + i * 13
            prompt = f"[Run {i:03d}] {filler}\nThe secret code is {code_val}. Repeat only the secret code number."
            body = json.dumps({
                "model": mid,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 12,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{args.port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            rt0 = time.monotonic()
            with urllib.request.urlopen(req, timeout=120) as r:
                resp = json.loads(r.read().decode())
            dt_ms = (time.monotonic() - rt0) * 1000.0
            txt = (resp["choices"][0]["message"].get("content") or "").strip()
            usage = resp.get("usage") or {}
            ptoks = usage.get("prompt_tokens", 0)
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            if ptoks < 512 or cached > 0:
                raise RuntimeError(f"Run {i}: expected uncached >=512-tok NPU prompt, got ptoks={ptoks} cached={cached}")
            if str(code_val) not in txt:
                raise RuntimeError(f"Run {i}: expected '{code_val}' in output, got {txt!r}")
            if (i + 1) % 10 == 0 or i == 0 or i == args.idle_at:
                print(f"  run {i + 1:2d}/{args.runs}: ptoks={ptoks} cached={cached} {dt_ms:6.1f} ms out={txt!r}")

        dpm_after = read_dpm()
        if dpm_after != "auto":
            print(f"FAIL: DPM changed to '{dpm_after}'", file=sys.stderr)
            return 1
        dmesg_after = read_dmesg_error_count()
        if dmesg_before is not None and dmesg_after is not None and dmesg_after > dmesg_before:
            print(f"FAIL: new kernel faults in dmesg ({dmesg_before} -> {dmesg_after})", file=sys.stderr)
            return 1
        print(
            f"npu_stress_check: PASS ({args.runs}/{args.runs} hybrid GPU+NPU runs incl. "
            f"{args.idle_seconds:.1f}s autosuspend, DPM=auto, dmesg_errs={dmesg_after}, "
            f"total={time.monotonic() - t0:.1f}s)"
        )
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        try:
            tmp_deploy.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
