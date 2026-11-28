#!/usr/bin/env python3
"""Fail-closed quantization oracle against gguf.quants.dequantize.

Covers every GGML quantization type used by Qwen3.8-27B (including IQ2_S, which
engine/tests/gguf_check.py previously skipped). Rejects NaN/Inf, refuses to
silently skip unknown tensor types in a GGUF file, and exits 1 on any failure.

Usage:
  quant_oracle.py --tool <path/to/gguf_rows> [model.gguf ...]
  quant_oracle.py --check-dequant <qtype_name> <raw.bin> <got.f32>
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
from gguf import GGMLQuantizationType as Q, GGUFReader
from gguf.quants import dequantize

# (block_bytes, block_elements, f16_scale_byte_offsets)
TYPES = {
    Q.Q4_0: (18, 32, [0]),
    Q.Q4_1: (20, 32, [0, 2]),
    Q.Q5_0: (22, 32, [0]),
    Q.Q5_1: (24, 32, [0, 2]),
    Q.Q8_0: (34, 32, [0]),
    Q.Q2_K: (84, 256, [80, 82]),
    Q.Q3_K: (110, 256, [108]),
    Q.Q4_K: (144, 256, [0, 2]),
    Q.Q5_K: (176, 256, [0, 2]),
    Q.Q6_K: (210, 256, [208]),
    Q.IQ2_XXS: (66, 256, [0]),
    Q.IQ2_XS: (74, 256, [0]),
    Q.IQ2_S: (82, 256, [0]),
    Q.IQ3_XXS: (98, 256, [0]),
    Q.IQ3_S: (110, 256, [0]),
    Q.IQ4_NL: (18, 32, [0]),
    Q.IQ4_XS: (136, 256, [0]),
}

NAME_TO_QTYPE = {q.name: q for q in TYPES}
NAME_TO_QTYPE.update({"F16": Q.F16, "BF16": Q.BF16, "F32": Q.F32})


def is_close_finite(got: np.ndarray, ref: np.ndarray, rtol: float = 1e-5) -> tuple[bool, float]:
    if got.shape != ref.shape:
        return False, float("inf")
    if not (np.all(np.isfinite(got)) and np.all(np.isfinite(ref))):
        return False, float("nan")
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    max_err = float(diff.max()) if diff.size else 0.0
    atol = 1e-7 * max(1.0, float(np.abs(ref).max())) if ref.size else 1e-7
    ok = bool(np.allclose(got, ref, rtol=rtol, atol=atol))
    return ok, max_err


def run_tool(tool: str, *args) -> None:
    subprocess.run([tool, *map(str, args)], check=True)


def check_synthetic(tool: str, tmp: str, rng: np.random.Generator) -> int:
    bad = 0
    for qtype, (bb, be, halves) in TYPES.items():
        blocks = rng.integers(0, 256, (64, bb), dtype=np.uint8)
        for h in halves:
            scales = rng.uniform(0.001, 0.05, 64).astype(np.float16).view(np.uint8).reshape(64, 2)
            blocks[:, h : h + 2] = scales
        ref = dequantize(blocks.reshape(-1), qtype).reshape(-1).astype(np.float32)
        src, dst = os.path.join(tmp, "in.bin"), os.path.join(tmp, "out.f32")
        with open(src, "wb") as f:
            f.write(blocks.tobytes())
        run_tool(tool, "dequant", int(qtype), src, dst)
        got = np.fromfile(dst, np.float32)
        ok, err = is_close_finite(got, ref)
        bad += int(not ok)
        print(f"{'PASS' if ok else 'FAIL'} {qtype.name:8s} {64 * be:6d} vals  max_err={err:.3e}")

    for qtype in (Q.F16, Q.BF16):
        x = rng.standard_normal(512).astype(np.float32)
        raw = x.astype(np.float16).tobytes() if qtype == Q.F16 else (x.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        ref = dequantize(np.frombuffer(raw, np.uint8), qtype).reshape(-1).astype(np.float32)
        src, dst = os.path.join(tmp, "in.bin"), os.path.join(tmp, "out.f32")
        with open(src, "wb") as f:
            f.write(raw)
        run_tool(tool, "dequant", int(qtype), src, dst)
        got = np.fromfile(dst, np.float32)
        ok, err = is_close_finite(got, ref)
        bad += int(not ok)
        print(f"{'PASS' if ok else 'FAIL'} {qtype.name:8s} {512:6d} vals  max_err={err:.3e}")
    return bad


def check_model(tool: str, tmp: str, path: str) -> int:
    bad = 0
    seen = set()
    reader = GGUFReader(path)
    for t in reader.tensors:
        qtype = Q(t.tensor_type)
        if len(t.shape) != 2:
            continue
        if qtype not in TYPES and qtype not in (Q.F16, Q.BF16, Q.F32):
            print(f"FAIL unsupported tensor type {qtype.name} on {t.name} in {path}")
            bad += 1
            continue
        if qtype in seen:
            continue
        seen.add(qtype)
        k = int(t.shape[0])
        ref = dequantize(np.asarray(t.data), qtype).reshape(-1, k)[:4].reshape(-1).astype(np.float32)
        dst = os.path.join(tmp, "t.f32")
        run_tool(tool, "tensor", path, t.name, 4, dst)
        got = np.fromfile(dst, np.float32)
        ok, err = is_close_finite(got, ref)
        bad += int(not ok)
        print(f"{'PASS' if ok else 'FAIL'} {qtype.name:8s} {t.name:36s} max_err={err:.3e}")
    if not seen:
        print(f"FAIL no 2D tensors checked in {path}")
        bad += 1
    return bad


def check_dequant_file(qtype_name: str, raw_path: str, got_path: str) -> int:
    if qtype_name not in NAME_TO_QTYPE:
        print(f"FAIL unknown qtype {qtype_name}")
        return 1
    qtype = NAME_TO_QTYPE[qtype_name]
    raw = np.fromfile(raw_path, dtype=np.uint8)
    got = np.fromfile(got_path, dtype=np.float32)
    ref = dequantize(raw, qtype).reshape(-1).astype(np.float32)
    ok, err = is_close_finite(got, ref)
    print(f"{'PASS' if ok else 'FAIL'} {qtype_name:8s} {ref.size} vals  max_err={err:.3e}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", help="Path to gguf_rows binary to verify")
    ap.add_argument("--check-dequant", nargs=3, metavar=("QTYPE", "RAW_BIN", "GOT_F32"))
    ap.add_argument("models", nargs="*")
    args = ap.parse_args()

    if args.check_dequant:
        return check_dequant_file(*args.check_dequant)

    if not args.tool:
        ap.error("provide --tool or --check-dequant")

    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as tmp:
        bad = check_synthetic(args.tool, tmp, rng)
        for m in args.models:
            bad += check_model(args.tool, tmp, m)
    print("quant_oracle: PASS" if bad == 0 else f"quant_oracle: FAIL ({bad} failures)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
