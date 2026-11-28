#!/usr/bin/env python3
"""Canonical fail-closed GPU/NPU benchmark & health runner.

Enforces clean conditions for every hardware run:
- Runs exclusively under benchlock when available.
- Logs GPU DPM level, GPU edge temperature, MemAvailable, and wall time.
- Fails if --require-auto-dpm is set and GPU DPM is pinned (not 'auto').
- Diffs dmesg before/after (when readable) and fails on any new MCE / MC28 /
  amdgpu fault / amdxdna TDR line.
- Never silently swallows non-zero exit codes.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

BAD_DMESG = re.compile(r"(mce|mc28|machine check|page fault|ring.*timeout|amdxdna.*(timeout|tdr|err)|gpu reset)", re.I)


def read_text(path: str) -> str:
    try:
        return open(path).read().strip()
    except OSError:
        return ""


def gpu_dpm_level() -> tuple[str, str]:
    for p in sorted(glob.glob("/sys/class/drm/card*/device/power_dpm_force_performance_level")):
        v = read_text(p)
        if v:
            return p, v
    return "", "unknown"


def gpu_temp_c() -> float | None:
    for p in sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/temp1_input")):
        v = read_text(p)
        if v.isdigit():
            return int(v) / 1000.0
    return None


def mem_avail_gib() -> float:
    for line in read_text("/proc/meminfo").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024.0 * 1024.0)
    return -1.0


def dmesg_bad_count() -> int | None:
    p = subprocess.run(["dmesg"], capture_output=True, text=True)
    if p.returncode != 0:
        return None
    return sum(1 for ln in p.stdout.splitlines() if BAD_DMESG.search(ln))


def is_ac_online() -> bool | None:
    found = False
    for tp in sorted(glob.glob("/sys/class/power_supply/*/type")):
        if read_text(tp) != "Mains":
            continue
        found = True
        if read_text(os.path.join(os.path.dirname(tp), "online")) == "1":
            return True
    return False if found else None


def set_power(mode: str) -> None:
    if is_ac_online() is False:
        raise RuntimeError(f"Refusing --power-{mode} while laptop is off AC mains power")
    powercfg = "/home/q/Development/Scratch/tools/powercfg.py"
    if not os.path.exists(powercfg):
        raise RuntimeError(f"powercfg.py not found at {powercfg}")
    subprocess.run(["python3", powercfg, mode], check=True)


def restore_power_stock() -> None:
    powercfg = "/home/q/Development/Scratch/tools/powercfg.py"
    if os.path.exists(powercfg):
        subprocess.run(["python3", powercfg, "stock"], check=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="benchlock label (e.g. stage0-gate or stage2-bench)")
    ap.add_argument("--require-auto-dpm", action="store_true", help="Fail if GPU DPM is not 'auto' before or after run")
    ap.add_argument("--power-work", action="store_true", help="Apply powercfg.py work before run and restore stock after")
    ap.add_argument("--power-limits", action="store_true", help="Apply powercfg.py limits (full power, fans auto)")
    ap.add_argument("--no-benchlock", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        ap.error("provide command after --")

    if args.power_work:
        set_power("work")
    elif args.power_limits:
        set_power("limits")

    dpm_path, dpm_before = gpu_dpm_level()
    if args.require_auto_dpm and dpm_before != "auto":
        print(f"bench_runner: FAIL require-auto-dpm violated before run (dpm={dpm_before!r} at {dpm_path})")
        if args.power_work:
            restore_power_stock()
        return 1

    t_before = gpu_temp_c()
    mem_before = mem_avail_gib()
    bad_before = dmesg_bad_count()

    benchlock = "/home/q/Development/Scratch/benchlock/benchlock"
    full_cmd = cmd
    if not args.no_benchlock and os.path.exists(benchlock):
        full_cmd = [benchlock, "run", args.label, "--", *cmd]

    t0 = time.monotonic()
    try:
        res = subprocess.run(full_cmd)
    finally:
        if args.power_work:
            restore_power_stock()
    dt = time.monotonic() - t0

    _, dpm_after = gpu_dpm_level()
    t_after = gpu_temp_c()
    mem_after = mem_avail_gib()
    bad_after = dmesg_bad_count()

    failed = res.returncode != 0
    if args.require_auto_dpm and dpm_after != "auto":
        print(f"bench_runner: FAIL require-auto-dpm violated after run (dpm={dpm_after!r})")
        failed = True
    if bad_before is not None and bad_after is not None and bad_after > bad_before:
        print(f"bench_runner: FAIL new dmesg fault/MCE/TDR lines ({bad_before} -> {bad_after})")
        failed = True

    meta = {
        "label": args.label,
        "rc": res.returncode,
        "wall_s": round(dt, 3),
        "dpm": [dpm_before, dpm_after],
        "gpu_temp_c": [t_before, t_after],
        "mem_avail_gib": [round(mem_before, 2), round(mem_after, 2)],
        "dmesg_bad": [bad_before, bad_after],
        "pass": not failed,
    }
    print("BENCH_META:", json.dumps(meta))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
