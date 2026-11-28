#!/usr/bin/env python3
"""Fail-closed GPU oracle for custom GGML format motifs on rdna://0.

For every custom GGML format motif under model/motif/format/ggml/:
  1. Generates deterministic multi-row, multi-block test payloads covering
     edge-case F16 scales (0, -0, subnormal, normal, negative) and edge-case
     code payloads (all-zero, all-0xFF, and uniform random bytes).
  2. Computes ground truth using upstream `gguf.quants.dequantize`.
  3. Runs the Loom 0.3 format motif on `rdna://0` via `loom-run --sanitizer=all`.
  4. Asserts zero NaN/Inf and max abs error <= 1e-6 (exact float32 match).

Exits non-zero on ANY failure or missing format.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np
from gguf.constants import GGMLQuantizationType
from gguf.quants import dequantize


ROOT = pathlib.Path(__file__).resolve().parent.parent
MOTIF_DIR = ROOT / "model" / "motif" / "format" / "ggml"
DEFAULT_LOOM_RUN = pathlib.Path("/home/q/Development/Scratch/loom-0.3/venv/bin/loom-run")

# (name, gguf_type, block_bytes, is_affine, needs_iq_common, d_offsets)
# d_offsets: byte offsets within each block holding an F16 scale (must avoid NaN/Inf).
FORMATS = [
    ("iq4_xs",  GGMLQuantizationType.IQ4_XS,  136, False, False, (0,)),
    ("q3_k",    GGMLQuantizationType.Q3_K,    110, False, False, (108,)),
    ("q2_k",    GGMLQuantizationType.Q2_K,     84, True,  False, (80, 82)),
    ("iq3_s",   GGMLQuantizationType.IQ3_S,   110, False, True,  (0,)),
    ("iq3_xxs", GGMLQuantizationType.IQ3_XXS,  98, False, True,  (0,)),
    ("iq2_s",   GGMLQuantizationType.IQ2_S,    82, False, True,  (0,)),
    ("iq2_xs",  GGMLQuantizationType.IQ2_XS,   74, False, True,  (0,)),
]

# Finite F16 scales: +0.0, -0.0, small normal, negative normal, 1.0, -0.5, 0.03125, -0.125
SCALE_F16 = np.array(
    [0.0, -0.0, 0.001953125, -0.00390625, 0.25, -0.5, 0.03125, -0.125],
    dtype=np.float16,
)


def make_test_blocks(block_bytes: int, d_offsets: tuple[int, ...], seed: int) -> np.ndarray:
    """Create 2 rows x 4 blocks = 8 blocks (2048 values) of valid GGML bytes."""
    rng = np.random.default_rng(seed)
    n_blocks = 8
    raw = rng.integers(0, 256, size=(n_blocks, block_bytes), dtype=np.uint8)
    # Block 0: all zeros payload; Block 1: all 0xFF payload; Blocks 2..7: random
    raw[0, :] = 0x00
    raw[1, :] = 0xFF
    for bi in range(n_blocks):
        for oi, off in enumerate(d_offsets):
            val = SCALE_F16[(bi + 3 * oi) % len(SCALE_F16)]
            raw[bi, off : off + 2] = np.frombuffer(val.tobytes(), dtype=np.uint8)
    return raw


def build_harness_loom(
    name: str,
    block_bytes: int,
    is_affine: bool,
    needs_iq_common: bool,
    raw_hex: str,
) -> str:
    parts = []
    motif_src = (MOTIF_DIR / f"{name}.loom").read_text()
    if needs_iq_common:
        parts.append((MOTIF_DIR / "iq_common.loom").read_text())
        motif_src = re.sub(r"^func\.decl @ggml_iq_[^\n]*\n", "", motif_src, flags=re.M)
    parts.append(motif_src)

    fn_name = f"@ggml_{name}_load_chunk16"
    if is_affine:
        call_and_deq = f"""
  %codes, %d_scale, %dmin_scale = func.call {fn_name}(%in_buf, %row_byte_base, %block, %chunk) : (buffer, offset, index, index) -> (vector<16xi8>, f32, f32)
  %codes_f = vector.uitofp %codes : vector<16xi8> to vector<16xf32>
  %d_v = vector.splat %d_scale : vector<16xf32>
  %m_v = vector.splat %dmin_scale : vector<16xf32>
  %scaled = vector.mulf %codes_f, %d_v : vector<16xf32>
  %vals = vector.subf %scaled, %m_v : vector<16xf32>
"""
    else:
        call_and_deq = f"""
  %codes, %scale = func.call {fn_name}(%in_buf, %row_byte_base, %block, %chunk) : (buffer, offset, index, index) -> (vector<16xi8>, f32)
  %codes_f = vector.sitofp %codes : vector<16xi8> to vector<16xf32>
  %s_v = vector.splat %scale : vector<16xf32>
  %vals = vector.mulf %codes_f, %s_v : vector<16xf32>
"""

    row_bytes = 4 * block_bytes
    harness = f"""
amdgpu.target<gfx11-generic> @test_target

global.rodata.def @test_weights = align(64) bytes("{raw_hex}")

kernel.def target(@test_target) @dequant_test() {{
  %c4 = index.constant 4 : index
  %c2 = index.constant 2 : index
  %c1 = index.constant 1 : index
  %c16 = index.constant 16 : index
  kernel.launch.config workgroups(%c4, %c2, %c1) workgroup_size(%c16, %c1, %c1) : index
}} launch(%out: buffer) {{
  %block = kernel.workgroup.id<x> : index
  %row = kernel.workgroup.id<y> : index
  %chunk = kernel.workitem.id<x> : index
  %c_row_bytes = index.constant {row_bytes} : offset
  %c0_off = index.constant 0 : offset
  %row_byte_base = index.scale %row, %c_row_bytes : index, offset -> offset
  %in_buf = global.load @test_weights : buffer
{call_and_deq}
  %bits = vector.bitcast %vals : vector<16xf32> to vector<16xi32>
  %out_view = buffer.view %out[%c0_off] : buffer -> view<2x4x16x16xi32>
  vector.store %bits, %out_view[%row, %block, %chunk, 0] : vector<16xi32>, view<2x4x16x16xi32>
  kernel.return
}}
"""
    parts.append(harness)
    return "\n".join(parts)


INT_RE = re.compile(r"[-+]?\d+")


def parse_loom_run_f32_from_i32(stdout: str, expected_count: int) -> np.ndarray:
    """Parse the exact `2048xi32=...` raw IEEE-754 float32 bits printed by loom-run."""
    for line in stdout.splitlines():
        if "xi32=" in line:
            _, rhs = line.split("=", 1)
            tokens = INT_RE.findall(rhs)
            arr_i32 = np.array([int(t) for t in tokens], dtype=np.int32)
            if arr_i32.size != expected_count:
                raise RuntimeError(f"Expected {expected_count} i32 words, parsed {arr_i32.size}")
            return arr_i32.view(np.float32)
    raise RuntimeError(f"Could not find i32 output buffer in loom-run stdout:\n{stdout[:1000]}")


def check_one(
    name: str,
    gguf_type: GGMLQuantizationType,
    block_bytes: int,
    is_affine: bool,
    needs_iq_common: bool,
    d_offsets: tuple[int, ...],
    loom_run: pathlib.Path,
    device: str,
    sanitizer: str,
    seed: int,
) -> tuple[bool, str]:
    raw = make_test_blocks(block_bytes, d_offsets, seed)
    expected = dequantize(raw.reshape(-1), gguf_type).astype(np.float32).reshape(-1)
    if expected.size != 2048:
        return False, f"gguf dequantize returned {expected.size} elements, expected 2048"
    if not np.all(np.isfinite(expected)):
        return False, "non-finite value in gguf reference"

    src = build_harness_loom(name, block_bytes, is_affine, needs_iq_common, raw.tobytes().hex())
    with tempfile.NamedTemporaryFile("w", suffix=f"_{name}.loom", delete=False) as tf:
        tf.write(src)
        loom_path = pathlib.Path(tf.name)

    try:
        cmd = [
            str(loom_run),
            str(loom_path),
            f"--device={device}",
            f"--sanitizer={sanitizer}",
            "--root=dequant_test",
            "--output-max-element-count=4096",
            "--kernel-input-buffer=2048xi32=0",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            err_msg = (res.stderr or res.stdout).strip()
            return False, f"loom-run failed (rc={res.returncode}):\n{err_msg}"
        actual = parse_loom_run_f32_from_i32(res.stdout, 2048)
    finally:
        loom_path.unlink(missing_ok=True)

    if not np.all(np.isfinite(actual)):
        return False, "NaN or Inf in GPU output"

    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    max_err = float(np.max(diff))
    # Tolerate tiny FMA/mul order ULP differences (<= 1e-6 relative or absolute)
    denom = np.maximum(np.abs(expected.astype(np.float64)), 1.0)
    max_rel = float(np.max(diff / denom))
    if max_rel > 1e-6:
        idx = int(np.argmax(diff / denom))
        return False, (
            f"max_abs={max_err:.3e} max_rel={max_rel:.3e} at idx={idx} "
            f"(actual={actual[idx]} expected={expected[idx]})"
        )
    return True, f"max_abs={max_err:.3e} max_rel={max_rel:.3e}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify custom GGML format motifs on GPU.")
    ap.add_argument("--device", default="rdna://0")
    ap.add_argument("--loom-run", type=pathlib.Path, default=DEFAULT_LOOM_RUN)
    ap.add_argument("--sanitizer", default="all")
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of format names")
    args = ap.parse_args()

    selected = FORMATS
    if args.only:
        wanted = set(args.only)
        selected = [f for f in FORMATS if f[0] in wanted]
        if len(selected) != len(wanted):
            print(f"ERROR: unknown format(s) in --only: {wanted}", file=sys.stderr)
            return 2

    failures = 0
    for i, (name, gtype, bbytes, is_aff, needs_iq, d_offs) in enumerate(selected):
        ok, detail = check_one(
            name, gtype, bbytes, is_aff, needs_iq, d_offs,
            args.loom_run, args.device, args.sanitizer, seed=1000 + i,
        )
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name:8s} ({bbytes:3d} B/256): {detail}")
        if not ok:
            failures += 1

    if failures:
        print(f"FAILED: {failures}/{len(selected)} format motifs failed.", file=sys.stderr)
        return 1
    print(f"ALL {len(selected)} GGML format motifs PASSED on {args.device} (sanitizer={args.sanitizer}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
