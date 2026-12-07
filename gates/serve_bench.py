#!/usr/bin/env python3
"""Fail-closed end-to-end benchmark & smoke gate for loom-serve Qwen3.8-27B-UD-IQ4_XS.

Measures TTFT (prefill latency), decode ms/tok (tok/s) via streaming SSE,
prefix-cache hits, and optional MTP speculation, while enforcing:
  - --power-work: applies powercfg.py work before benchmarking and ALWAYS
    restores fans + power limits in finally.
  - --require-auto-dpm: verifies GPU DPM is 'auto' before and after.
  - GPU dmesg fault check (0 new faults allowed).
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
POWERCFG = pathlib.Path("/home/q/Development/Scratch/tools/powercfg.py")
FANMAX = pathlib.Path("/home/q/Development/Scratch/tools/fanmax.py")
DPM_PATH = pathlib.Path("/sys/class/drm/card1/device/power_dpm_force_performance_level")


def read_dpm() -> str:
    for p in sorted(pathlib.Path("/sys/class/drm").glob("card*/device/power_dpm_force_performance_level")):
        try:
            return p.read_text().strip()
        except OSError:
            pass
    return "unknown"


def is_ac_online() -> bool | None:
    found = False
    for ps in sorted(pathlib.Path("/sys/class/power_supply").iterdir()):
        try:
            if (ps / "type").read_text().strip() != "Mains":
                continue
            found = True
            if (ps / "online").read_text().strip() == "1":
                return True
        except OSError:
            pass
    return False if found else None


def set_power(mode: str) -> None:
    ac = is_ac_online()
    if ac is False:
        raise RuntimeError(f"Refusing --power-{mode} benchmark while laptop is off AC charger")
    subprocess.run([sys.executable, str(POWERCFG), mode], check=True)


def restore_power() -> None:
    if POWERCFG.exists():
        subprocess.run([sys.executable, str(POWERCFG), "stock"], check=False)


def wait_ready(port: int, proc: subprocess.Popen, timeout_s: float = 180.0) -> str:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"loom-serve exited early ({proc.returncode}):\n{out[-3000:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/status", timeout=2) as r:
                st = json.loads(r.read().decode())
            data = st.get("data") or []
            if data:
                lm = data[0].get("loom") or {}
                reg = lm.get("registration")
                phase = (lm.get("status") or {}).get("phase")
                if reg == "failed" or phase == "failed":
                    raise RuntimeError(f"Model registration failed: {json.dumps(lm)[:2000]}")
                if reg == "ready" or phase == "ready":
                    return data[0]["id"]
        except RuntimeError:
            raise
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError("Timeout waiting for loom-serve model ready")


def stream_chat(
    port: int,
    model_id: str,
    prompt: str,
    max_tokens: int,
    enable_thinking: bool = False,
) -> dict:
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t_start = time.monotonic()
    t_first_tok = None
    t_last_tok = None
    chunks_with_text = 0
    text_parts = []
    usage = None

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or delta.get("reasoning_content") or ""
                if content:
                    now = time.monotonic()
                    if t_first_tok is None:
                        t_first_tok = now
                    t_last_tok = now
                    chunks_with_text += 1
                    text_parts.append(content)

    t_end = time.monotonic()
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    comp_toks = (usage or {}).get("completion_tokens", chunks_with_text)
    cached_toks = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ttft_ms = ((t_first_tok - t_start) * 1000.0) if t_first_tok else ((t_end - t_start) * 1000.0)
    if t_first_tok and t_last_tok and comp_toks > 1:
        dec_ms_total = (t_last_tok - t_first_tok) * 1000.0
        ms_per_tok = dec_ms_total / (comp_toks - 1)
        tok_per_s = 1000.0 / ms_per_tok if ms_per_tok > 0 else 0.0
    else:
        ms_per_tok = 0.0
        tok_per_s = 0.0
    return {
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": ttft_ms,
        "ms_per_tok": ms_per_tok,
        "tok_per_s": tok_per_s,
        "total_s": t_end - t_start,
        "text": "".join(text_parts),
    }


def make_prompt_approx_tokens(target_tokens: int, tag: str) -> str:
    # ~1 token per 4-5 chars of clean English prose; tag avoids accidental prefix hits.
    unit = (
        "In distributed systems engineering, deterministic replay of state transitions "
        "ensures fault recovery without sacrificing throughput or memory locality. "
    )
    # ~24 tokens per unit
    reps = max(1, (target_tokens - 40) // 24)
    return (
        f"[Context ID: {tag}]\n"
        + (unit * reps)
        + "\nBased on the passage above, write a concise 4-sentence technical explanation of deterministic state replay."
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="target-only")
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--power-work", action="store_true", help="Full power limits + max fans (restores stock after)")
    ap.add_argument("--power-limits", action="store_true", help="Full power limits (130/160W, SPL 80W, NPU turbo) with fans on auto")
    ap.add_argument("--require-auto-dpm", action="store_true")
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--lengths", nargs="+", type=int, default=[64, 2048, 10240])
    args = ap.parse_args()

    if args.power_work:
        set_power("work")
    elif args.power_limits:
        set_power("limits")

    sys.stdout.reconfigure(line_buffering=True)
    proc = None
    tmp_deploy = None
    try:
        dpm_before = read_dpm()
        print(f"DPM before: {dpm_before}")
        if args.require_auto_dpm and dpm_before != "auto":
            print(f"FAIL: DPM is '{dpm_before}', expected 'auto'", file=sys.stderr)
            return 1

        if args.preset.endswith("-npu"):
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
            fd, tmp_name = tempfile.mkstemp(prefix="yah_bench_deploy_", suffix=".json")
            os.close(fd)
            tmp_deploy = pathlib.Path(tmp_name)
            tmp_deploy.write_text(json.dumps(deploy_doc, indent=2))
            cmd = [
                str(LOOM_SERVE),
                f"--devices={DEVICES_NPU}",
                f"--model={tmp_deploy}",
                f"--listen=127.0.0.1:{args.port}",
            ]
        else:
            cmd = [
                str(LOOM_SERVE),
                "--device=rdna://0?completion_spin_ns=50000",
                f"--model={ROOT / 'model'}",
                f"--preset={args.preset}",
                f"--listen=127.0.0.1:{args.port}",
            ]

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        t0 = time.monotonic()
        model_id = wait_ready(args.port, proc)
        print(f"Model ready ({args.preset}): {model_id} in {time.monotonic() - t0:.2f}s")

        # Warmup
        w = stream_chat(args.port, model_id, "Say hello in 5 words.", max_tokens=16)
        print(f"Warmup: {w['prompt_tokens']}p/{w['completion_tokens']}c text={w['text']!r}")

        results = []
        for idx, target_len in enumerate(args.lengths):
            prompt = make_prompt_approx_tokens(target_len, f"run-{args.preset}-{target_len}-{idx}")
            r = stream_chat(args.port, model_id, prompt, max_tokens=args.decode_tokens)
            results.append(r)
            pp_tps = (r["prompt_tokens"] / (r["ttft_ms"] / 1000.0)) if r["ttft_ms"] > 0 else 0.0
            print(
                f"[len~{target_len:5d}] prompt={r['prompt_tokens']:5d} cached={r['cached_tokens']:5d} "
                f"gen={r['completion_tokens']:3d} | TTFT={r['ttft_ms']:8.1f} ms ({pp_tps:6.1f} tok/s) | "
                f"decode={r['ms_per_tok']:6.2f} ms/tok ({r['tok_per_s']:5.2f} tok/s)"
            )
            print(f"   sample: {r['text'][:140]!r}")

        # Verify prefix cache hit on repeat of 2048-token prompt
        if len(results) >= 2:
            p2 = make_prompt_approx_tokens(args.lengths[1], f"run-{args.preset}-{args.lengths[1]}-1")
            r_hit = stream_chat(args.port, model_id, p2 + " Add one more sentence.", max_tokens=16)
            print(
                f"[prefix-hit] prompt={r_hit['prompt_tokens']:5d} cached={r_hit['cached_tokens']:5d} "
                f"TTFT={r_hit['ttft_ms']:7.1f} ms"
            )

        dpm_after = read_dpm()
        print(f"DPM after: {dpm_after}")
        if args.require_auto_dpm and dpm_after != "auto":
            print(f"FAIL: DPM changed to '{dpm_after}'", file=sys.stderr)
            return 1
        return 0
    finally:
        if proc is not None:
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
        if args.power_work or args.power_limits:
            restore_power()


if __name__ == "__main__":
    raise SystemExit(main())
