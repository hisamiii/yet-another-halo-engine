#!/usr/bin/env python3
"""Fail-closed GPU oracle for all 8 custom GGML linear kernels (Q8_1_x4 GEMV + F16 WMMA GEMM).

Verifies every format in {iq4_xs, q3_k, iq3_s, iq3_xxs, iq2_s, iq2_xs, iq4_nl, q2_k}:
  1. Q8_1_x4 decode GEMV (`@ggml.ud.signed.q8_1_x4.body` / `@ggml.q2_k.q8_1_x4.body`)
     on M=3, K=512, N=19 (non-multiple-of-8 tail channels) against exact f64 reference
     using `gguf.quants.dequantize`.
  2. F16 WMMA prefill GEMM (`@ggml.ud.f16_wmma.body`) in both overwrite and residual-add
     modes on M=70, K=512, N=70 (multi-tile + non-multiple-of-64 tails) against exact
     f64 reference over F16-rounded operands.

Runs on live `rdna://0` with `--sanitizer=all`. Exits non-zero on ANY failure.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np
from gguf.constants import GGMLQuantizationType
from gguf.quants import dequantize


ROOT = pathlib.Path(__file__).resolve().parent.parent
FMT_DIR = ROOT / "model" / "motif" / "format" / "ggml"
LIN_DIR = ROOT / "model" / "motif" / "linear" / "ggml"
LIB_DIR = pathlib.Path("/home/q/Development/Scratch/loom-0.3/hrx-loom-library")
DEFAULT_LOOM_RUN = pathlib.Path("/home/q/Development/Scratch/loom-0.3/venv/bin/loom-run")

# (fmt_id, name, gguf_type, block_bytes, is_affine, d_offsets, file_name)
FORMATS = [
    (0, "iq4_xs",  GGMLQuantizationType.IQ4_XS,  136, False, (0,),      "iq4_xs.loom"),
    (1, "q3_k",    GGMLQuantizationType.Q3_K,    110, False, (108,),    "q3_k.loom"),
    (2, "iq3_s",   GGMLQuantizationType.IQ3_S,   110, False, (0,),      "iq3_s.loom"),
    (3, "iq3_xxs", GGMLQuantizationType.IQ3_XXS,  98, False, (0,),      "iq3_xxs.loom"),
    (4, "iq2_s",   GGMLQuantizationType.IQ2_S,    82, False, (0,),      "iq2_s.loom"),
    (5, "iq2_xs",  GGMLQuantizationType.IQ2_XS,   74, False, (0,),      "iq2_xs.loom"),
    (6, "iq4_nl",  GGMLQuantizationType.IQ4_NL,  144, False, None,      "iq4_nl_chunk16.loom"),
    (7, "q2_k",    GGMLQuantizationType.Q2_K,     84, True,  (80, 82),  "q2_k.loom"),
]

# Extra standard formats tested on WMMA (their GEMVs live in hrx-loom-library)
WMMA_STD_FORMATS = [
    (8,  "q4_k", GGMLQuantizationType.Q4_K, 144, (0, 2)),
    (9,  "q5_k", GGMLQuantizationType.Q5_K, 176, (0, 2)),
    (10, "q6_k", GGMLQuantizationType.Q6_K, 210, (208,)),
    (11, "q8_0", GGMLQuantizationType.Q8_0, 272, "q8_0"),
]

INT_RE = re.compile(r"[-+]?\d+")


def make_weight_matrix(
    n_rows: int, k: int, gguf_type: GGMLQuantizationType, block_bytes: int, d_offsets, seed: int
) -> tuple[bytes, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_blocks = n_rows * (k // 256)
    raw = rng.integers(0, 256, size=(n_blocks, block_bytes), dtype=np.uint8)
    scales = rng.uniform(-0.08, 0.08, size=(n_blocks, 8)).astype(np.float16)
    if d_offsets is None:
        # IQ4_NL: 8 sub-blocks of 18 bytes each, F16 scale at sub-block offset 0
        for bi in range(n_blocks):
            for sb in range(8):
                raw[bi, sb * 18 : sb * 18 + 2] = np.frombuffer(scales[bi, sb].tobytes(), dtype=np.uint8)
        w_f32 = dequantize(raw.reshape(-1), gguf_type).astype(np.float32).reshape(n_rows, k)
    elif d_offsets == "q8_0":
        # Q8_0: 8 sub-blocks of 34 bytes each, F16 scale at sub-block offset 0
        for bi in range(n_blocks):
            for sb in range(8):
                raw[bi, sb * 34 : sb * 34 + 2] = np.frombuffer(scales[bi, sb].tobytes(), dtype=np.uint8)
        w_f32 = dequantize(raw.reshape(-1), gguf_type).astype(np.float32).reshape(n_rows, k)
    else:
        for bi in range(n_blocks):
            for oi, off in enumerate(d_offsets):
                raw[bi, off : off + 2] = np.frombuffer(scales[bi, oi].tobytes(), dtype=np.uint8)
        w_f32 = dequantize(raw.reshape(-1), gguf_type).astype(np.float32).reshape(n_rows, k)
    assert np.all(np.isfinite(w_f32)), "non-finite weight reference"
    return raw.tobytes(), w_f32


def encode_q8_1_x4(x: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Encode [M, K] f32 matrix into GGML Q8_1_x4 (144 B per 128 values) and return dequantized x."""
    M, K = x.shape
    assert K % 128 == 0
    out = bytearray()
    x_deq = np.zeros_like(x, dtype=np.float64)
    for m in range(M):
        for g in range(K // 128):
            ds_bytes = bytearray()
            qs_bytes = bytearray()
            for b in range(4):
                seg = x[m, g * 128 + b * 32 : g * 128 + (b + 1) * 32].astype(np.float32)
                amax = float(np.max(np.abs(seg)))
                d_f16 = np.float16(amax / 127.0) if amax > 0 else np.float16(0.0)
                d = float(d_f16)
                if d > 0.0:
                    q = np.clip(np.round(seg / d), -127, 127).astype(np.int8)
                else:
                    q = np.zeros(32, dtype=np.int8)
                s_f16 = np.float16(float(np.sum(q.astype(np.int32))) * d)
                ds_bytes.extend(d_f16.tobytes())
                ds_bytes.extend(s_f16.tobytes())
                qs_bytes.extend(q.tobytes())
                x_deq[m, g * 128 + b * 32 : g * 128 + (b + 1) * 32] = q.astype(np.float64) * d
            out.extend(ds_bytes)
            out.extend(qs_bytes)
    return bytes(out), x_deq


def collect_common_sources() -> str:
    """Concatenate all format motifs + q8_1_x4 + affine_dot with duplicate decls stripped."""
    files = [
        LIB_DIR / "motif" / "format" / "ggml" / "q8_1_x4.loom",
        LIB_DIR / "motif" / "format" / "ggml" / "q4_k.loom",
        LIB_DIR / "motif" / "format" / "ggml" / "q5_k.loom",
        LIB_DIR / "motif" / "format" / "ggml" / "q6_k.loom",
        LIB_DIR / "motif" / "format" / "ggml" / "q8_0.loom",
        LIB_DIR / "motif" / "linear" / "ggml" / "affine_dot.loom",
        LIB_DIR / "motif" / "tensor" / "matrix_staging.loom",
        FMT_DIR / "iq_common.loom",
        FMT_DIR / "iq4_xs.loom",
        FMT_DIR / "q3_k.loom",
        FMT_DIR / "iq3_s.loom",
        FMT_DIR / "iq3_xxs.loom",
        FMT_DIR / "iq2_s.loom",
        FMT_DIR / "iq2_xs.loom",
        FMT_DIR / "iq4_nl_chunk16.loom",
        FMT_DIR / "q2_k.loom",
        LIN_DIR / "ud_q8_1_x4.loom",
        LIN_DIR / "ud_f16_wmma.loom",
    ]
    raw = "\n\n".join(p.read_text() for p in files)
    # Remove func.decl / template.decl whose symbols are defined in this combined module.
    defined_funcs = set(re.findall(r"func\.def\b[^@]*(@[\w.]+)", raw))
    defined_tmpls = set(re.findall(r"template\.decl\s+(@[\w.]+)", raw))
    lines = []
    seen_tdecl = set()
    for line in raw.splitlines():
        m_f = re.match(r"^\s*func\.decl\s+(@[\w.]+)", line)
        if m_f and m_f.group(1) in defined_funcs:
            continue
        m_t = re.match(r"^\s*template\.decl\s+(@[\w.]+)", line)
        if m_t:
            sym = m_t.group(1)
            if sym in seen_tdecl:
                continue
            seen_tdecl.add(sym)
        lines.append(line)
    return "\n".join(lines)


def parse_i32_as_f32(stdout: str, count: int) -> np.ndarray:
    for line in stdout.splitlines():
        if "xi32=" in line:
            _, rhs = line.split("=", 1)
            vals = [int(t) for t in INT_RE.findall(rhs)]
            if len(vals) != count:
                raise RuntimeError(f"Expected {count} i32s, got {len(vals)}")
            return np.array(vals, dtype=np.int32).view(np.float32)
    raise RuntimeError(f"Missing i32 buffer in loom-run output:\n{stdout[:800]}")


def run_loom(src: str, out_count: int, loom_run: pathlib.Path, device: str, sanitizer: str, init_buf: str | None = None) -> np.ndarray:
    with tempfile.NamedTemporaryFile("w", suffix=".loom", delete=False) as tf:
        tf.write(src)
        path = pathlib.Path(tf.name)
    try:
        buf_arg = init_buf if init_buf is not None else f"--kernel-input-buffer={out_count}xi32=0"
        cmd = [
            str(loom_run),
            str(path),
            f"--device={device}",
            f"--sanitizer={sanitizer}",
            "--root=test_kernel",
            f"--output-max-element-count={out_count + 16}",
            buf_arg,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0:
            raise RuntimeError(f"loom-run failed (rc={res.returncode}):\n{(res.stderr or res.stdout).strip()}")
        return parse_i32_as_f32(res.stdout, out_count)
    finally:
        path.unlink(missing_ok=True)


def check_gemv(common_src: str, fmt_id: int, name: str, gtype, bbytes: int, is_aff: bool, d_offs, loom_run, device, sanitizer, M: int = 4, residual: bool = False) -> tuple[bool, str]:
    K, N = 512, 19
    rng = np.random.default_rng(2000 + fmt_id + M * 37 + (500 if residual else 0))
    x = rng.normal(0.0, 0.5, size=(M, K)).astype(np.float32)
    q8_bytes, x_deq = encode_q8_1_x4(x)
    w_bytes, w_deq = make_weight_matrix(N, K, gtype, bbytes, d_offs, seed=3000 + fmt_id)
    ref_mm = x_deq @ w_deq.astype(np.float64).T
    if residual:
        init_val = np.full((M, N), 1.25, dtype=np.float32)
        expected = (init_val.astype(np.float64) + ref_mm).reshape(-1)
        init_i32 = int(np.array([1.25], dtype=np.float32).view(np.int32)[0])
        init_buf = f"--kernel-input-buffer={M * N}xi32={init_i32}"
        res_lit = "true"
    else:
        expected = ref_mm.reshape(-1)
        init_buf = f"--kernel-input-buffer={M * N}xi32=0"
        res_lit = "false"

    gy = (M + 3) // 4
    body_tmpl = "@ggml.ud.affine.q8_1_x4.cohort.body" if is_aff else "@ggml.ud.signed.q8_1_x4.cohort.body"
    body_call = f"""
  %fmt = index.constant {fmt_id} : index
  %bb = index.constant {bbytes} : offset
  %res = scalar.constant {res_lit} : i1
  template.apply<{body_tmpl}>(%fmt, %bb, %res, %m, %k, %n, %x, %w, %out) : (index, offset, i1, index, index, index, buffer, buffer, buffer)
"""

    harness = f"""
amdgpu.target<gfx11-generic> @t {{subgroup_size = 32}}
global.rodata.def @g_x = align(64) bytes("{q8_bytes.hex()}")
global.rodata.def @g_w = align(64) bytes("{w_bytes.hex()}")

kernel.def target(@t) @test_kernel() {{
  %gx = index.constant 3 : index
  %gy = index.constant {gy} : index
  %c1 = index.constant 1 : index
  %wg = index.constant 256 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%wg, %c1, %c1) : index
}} launch(%out: buffer) {{
  %m = index.constant {M} : index
  %k = index.constant {K} : index
  %n = index.constant {N} : index
  %x = global.load @g_x : buffer
  %w = global.load @g_w : buffer
  {body_call}
  kernel.return
}}
"""
    actual = run_loom(common_src + "\n" + harness, M * N, loom_run, device, sanitizer, init_buf=init_buf)
    if not np.all(np.isfinite(actual)):
        return False, "NaN/Inf in GEMV output"
    diff = np.abs(actual.astype(np.float64) - expected)
    denom = np.maximum(np.abs(expected), 1.0)
    max_abs = float(np.max(diff))
    max_rel = float(np.max(diff / denom))
    if max_rel > 2e-5:
        idx = int(np.argmax(diff / denom))
        return False, f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} at {idx} (got={actual[idx]} exp={expected[idx]})"
    return True, f"max_abs={max_abs:.3e} max_rel={max_rel:.3e}"


def to_atiled_f16(x_f16: np.ndarray) -> np.ndarray:
    """Pack [M, K] float16 into fragment-major [ceil(M/16), ceil(K/16), 16, 16] float16."""
    m, k = x_f16.shape
    mp = ((m + 15) // 16) * 16
    kp = ((k + 15) // 16) * 16
    pad = np.zeros((mp, kp), dtype=np.float16)
    pad[:m, :k] = x_f16
    return pad.reshape(mp // 16, 16, kp // 16, 16).transpose(0, 2, 1, 3).copy()


def from_atiled_f16(x_tiled: np.ndarray, m: int, k: int) -> np.ndarray:
    """Unpack fragment-major [ceil(M/16), ceil(K/16), 16, 16] float16 to [M, K]."""
    mp = ((m + 15) // 16) * 16
    kp = ((k + 15) // 16) * 16
    arr = x_tiled.reshape(mp // 16, kp // 16, 16, 16).transpose(0, 2, 1, 3).reshape(mp, kp)
    return arr[:m, :k].copy()


def check_wmma(common_src: str, fmt_id: int, name: str, gtype, bbytes: int, d_offs, residual: bool, loom_run, device, sanitizer, input_f16: bool = True) -> tuple[bool, str]:
    M, K, N = 135, 512, 135
    rng = np.random.default_rng(4000 + fmt_id + (100 if residual else 0))
    x = rng.normal(0.0, 0.5, size=(M, K)).astype(np.float32)
    x_raw = to_atiled_f16(x.astype(np.float16)) if input_f16 else x
    w_bytes, w_deq = make_weight_matrix(N, K, gtype, bbytes, d_offs, seed=5000 + fmt_id)
    x_h = x.astype(np.float16).astype(np.float64)
    w_h = w_deq.astype(np.float16).astype(np.float64)
    ref_mm = x_h @ w_h.T
    if residual:
        init_val = np.full((M, N), 1.25, dtype=np.float32)
        expected = (init_val.astype(np.float64) + ref_mm).reshape(-1)
        init_i32 = int(np.array([1.25], dtype=np.float32).view(np.int32)[0])
        init_buf = f"--kernel-input-buffer={M * N}xi32={init_i32}"
        res_lit = "true"
    else:
        expected = ref_mm.reshape(-1)
        init_buf = f"--kernel-input-buffer={M * N}xi32=0"
        res_lit = "false"
    in_f16_lit = "true" if input_f16 else "false"

    harness = f"""
amdgpu.target<gfx11-generic> @t {{subgroup_size = 32}}
global.rodata.def @g_x = align(64) bytes("{x_raw.tobytes().hex()}")
global.rodata.def @g_w = align(64) bytes("{w_bytes.hex()}")

kernel.def target(@t) @test_kernel() {{
  %gx = index.constant 4 : index
  %c1 = index.constant 1 : index
  %wg = index.constant 256 : index
  kernel.launch.config workgroups(%gx, %c1, %c1) workgroup_size(%wg, %c1, %c1) : index
}} launch(%out: buffer) {{
  %fmt = index.constant {fmt_id} : index
  %bb = index.constant {bbytes} : offset
  %in_f16 = scalar.constant {in_f16_lit} : i1
  %res = scalar.constant {res_lit} : i1
  %m = index.constant {M} : index
  %k = index.constant {K} : index
  %n = index.constant {N} : index
  %x = global.load @g_x : buffer
  %w = global.load @g_w : buffer
  template.apply<@ggml.ud.f16_wmma.body>(%fmt, %bb, %in_f16, %res, %m, %k, %n, %x, %w, %out) : (index, offset, i1, i1, index, index, index, buffer, buffer, buffer)
  kernel.return
}}
"""
    actual = run_loom(common_src + "\n" + harness, M * N, loom_run, device, sanitizer, init_buf=init_buf)
    if not np.all(np.isfinite(actual)):
        return False, "NaN/Inf in WMMA output"
    diff = np.abs(actual.astype(np.float64) - expected)
    abs_norm = (np.abs(x_h) @ np.abs(w_h).T).reshape(-1)
    denom = np.maximum(abs_norm, 1.0)
    max_abs = float(np.max(diff))
    max_rel = float(np.max(diff / denom))
    if max_rel > 5e-4:
        idx = int(np.argmax(diff / denom))
        return False, f"max_abs={max_abs:.3e} max_rel_norm={max_rel:.3e} at {idx} (got={actual[idx]} exp={expected[idx]})"
    return True, f"max_abs={max_abs:.3e} max_rel_norm={max_rel:.3e}"


def check_af512(common_src: str, fmt_id: int, name: str, gtype, bbytes: int, d_offs, residual: bool, loom_run, device, sanitizer, input_f16: bool = True) -> tuple[bool, str]:
    M, K, N = 530, 512, 135
    rng = np.random.default_rng(6000 + fmt_id + (100 if residual else 0) + (200 if not input_f16 else 0))
    x = rng.normal(0.0, 0.5, size=(M, K)).astype(np.float32)
    x_raw = to_atiled_f16(x.astype(np.float16)) if input_f16 else x
    w_bytes, w_deq = make_weight_matrix(N, K, gtype, bbytes, d_offs, seed=7000 + fmt_id)
    x_h = x.astype(np.float16).astype(np.float64)
    w_h = w_deq.astype(np.float16).astype(np.float64)
    ref_mm = x_h @ w_h.T
    if residual:
        init_val = np.full((M, N), 1.25, dtype=np.float32)
        expected = (init_val.astype(np.float64) + ref_mm).reshape(-1)
        init_i32 = int(np.array([1.25], dtype=np.float32).view(np.int32)[0])
        init_buf = f"--kernel-input-buffer={M * N}xi32={init_i32}"
        res_lit = "true"
    else:
        expected = ref_mm.reshape(-1)
        init_buf = f"--kernel-input-buffer={M * N}xi32=0"
        res_lit = "false"
    in_f16_lit = "true" if input_f16 else "false"
    gx = ((M + 511) // 512) * ((N + 127) // 128)
    harness = f"""
amdgpu.target<gfx11-generic> @t {{subgroup_size = 32}}
global.rodata.def @g_x = align(64) bytes("{x_raw.tobytes().hex()}")
global.rodata.def @g_w = align(64) bytes("{w_bytes.hex()}")

kernel.def target(@t) @test_kernel() {{
  %gx = index.constant {gx} : index
  %c1 = index.constant 1 : index
  %wg = index.constant 512 : index
  kernel.launch.config workgroups(%gx, %c1, %c1) workgroup_size(%wg, %c1, %c1) : index
}} launch(%out: buffer) {{
  %fmt = index.constant {fmt_id} : index
  %bb = index.constant {bbytes} : offset
  %in_f16 = scalar.constant {in_f16_lit} : i1
  %res = scalar.constant {res_lit} : i1
  %m = index.constant {M} : index
  %k = index.constant {K} : index
  %n = index.constant {N} : index
  %x = global.load @g_x : buffer
  %w = global.load @g_w : buffer
  template.apply<@ggml.ud.f16_af512.body>(%fmt, %bb, %in_f16, %res, %m, %k, %n, %x, %w, %out) : (index, offset, i1, i1, index, index, index, buffer, buffer, buffer)
  kernel.return
}}
"""
    actual = run_loom(common_src + "\n" + harness, M * N, loom_run, device, sanitizer, init_buf=init_buf)
    if not np.all(np.isfinite(actual)):
        return False, "NaN/Inf in AF512 output"
    diff = np.abs(actual.astype(np.float64) - expected)
    abs_norm = (np.abs(x_h) @ np.abs(w_h).T).reshape(-1)
    denom = np.maximum(abs_norm, 1.0)
    max_abs = float(np.max(diff))
    max_rel = float(np.max(diff / denom))
    if max_rel > 5e-4:
        idx = int(np.argmax(diff / denom))
        return False, f"max_abs={max_abs:.3e} max_rel_norm={max_rel:.3e} at {idx} (got={actual[idx]} exp={expected[idx]})"
    return True, f"max_abs={max_abs:.3e} max_rel_norm={max_rel:.3e}"


def check_swiglu_af512(common_src: str, g_spec, u_spec, loom_run, device, sanitizer) -> tuple[bool, str]:
    gfid, gname, gtype, gbb, goffs = g_spec
    ufid, uname, utype, ubb, uoffs = u_spec
    M, K, N = 530, 512, 71
    rng = np.random.default_rng(8000 + gfid * 16 + ufid)
    x = rng.normal(0.0, 0.015, size=(M, K)).astype(np.float32)
    x_f16 = x.astype(np.float16)
    x_raw = to_atiled_f16(x_f16)
    wg_bytes, wg_deq = make_weight_matrix(N, K, gtype, gbb, goffs, seed=8100 + gfid)
    wu_bytes, wu_deq = make_weight_matrix(N, K, utype, ubb, uoffs, seed=8200 + ufid)
    x_h = x_f16.astype(np.float64)
    g_ref = x_h @ wg_deq.astype(np.float16).astype(np.float64).T
    u_ref = x_h @ wu_deq.astype(np.float16).astype(np.float64).T
    silu_g = g_ref / (1.0 + np.exp(-np.clip(g_ref, -60.0, 60.0)))
    expected = (silu_g * u_ref).astype(np.float16).astype(np.float64).reshape(-1)
    gx = ((M + 511) // 512) * ((N + 63) // 64)
    mp = ((M + 15) // 16) * 16
    np_pad = ((N + 15) // 16) * 16
    out_i32 = (mp * np_pad) // 2
    harness = f"""
amdgpu.target<gfx11-generic> @t {{subgroup_size = 32}}
global.rodata.def @g_x = align(64) bytes("{x_raw.tobytes().hex()}")
global.rodata.def @g_wg = align(64) bytes("{wg_bytes.hex()}")
global.rodata.def @g_wu = align(64) bytes("{wu_bytes.hex()}")

kernel.def target(@t) @test_kernel() {{
  %gx = index.constant {gx} : index
  %c1 = index.constant 1 : index
  %wg = index.constant 512 : index
  kernel.launch.config workgroups(%gx, %c1, %c1) workgroup_size(%wg, %c1, %c1) : index
}} launch(%out: buffer) {{
  %gfmt = index.constant {gfid} : index
  %gbb = index.constant {gbb} : offset
  %ufmt = index.constant {ufid} : index
  %ubb = index.constant {ubb} : offset
  %m = index.constant {M} : index
  %k = index.constant {K} : index
  %n = index.constant {N} : index
  %x = global.load @g_x : buffer
  %wg_b = global.load @g_wg : buffer
  %wu_b = global.load @g_wu : buffer
  template.apply<@ggml.ud.f16_wmma_swiglu_pair.body>(%gfmt, %gbb, %ufmt, %ubb, %m, %k, %n, %x, %wg_b, %wu_b, %out) : (index, offset, index, offset, index, index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}
"""
    raw_f32 = run_loom(common_src + "\n" + harness, out_i32, loom_run, device, sanitizer, init_buf=f"--kernel-input-buffer={out_i32}xi32=0")
    actual = from_atiled_f16(raw_f32.view(np.float16), M, N).astype(np.float64).reshape(-1)
    if not np.all(np.isfinite(actual)):
        return False, "NaN/Inf in SwiGLU AF512 output"
    diff = np.abs(actual - expected)
    wg_abs = np.abs(wg_deq.astype(np.float16).astype(np.float64))
    wu_abs = np.abs(wu_deq.astype(np.float16).astype(np.float64))
    g_norm = (np.abs(x_h) @ wg_abs.T).reshape(-1)
    u_norm = (np.abs(x_h) @ wu_abs.T).reshape(-1)
    # First-order FP16 GEMM error propagation through silu(g) * u plus F16 output rounding.
    scale_ref = np.maximum(np.abs(expected) * 2.0 + np.abs(u_ref.reshape(-1)) * g_norm + np.abs(silu_g.reshape(-1)) * u_norm, 1.0)
    max_abs = float(np.max(diff))
    max_rel = float(np.max(diff / scale_ref))
    if max_rel > 1e-3:
        idx = int(np.argmax(diff / scale_ref))
        return False, f"max_abs={max_abs:.3e} max_rel_norm={max_rel:.3e} at {idx} (got={actual[idx]} exp={expected[idx]})"
    return True, f"max_abs={max_abs:.3e} max_rel_norm={max_rel:.3e}"


def check_kres_persist(common_src: str, fmt_id: int, name: str, gtype, bbytes: int, d_offs, M: int, K: int, W_K: int, N: int, loom_run, device, sanitizer) -> tuple[bool, str]:
    rng = np.random.default_rng(9000 + fmt_id * 17 + M + K)
    x = rng.normal(0.0, 0.25, size=(M, K)).astype(np.float32)
    x_raw = to_atiled_f16(x.astype(np.float16))
    w_bytes, w_deq_full = make_weight_matrix(N, W_K, gtype, bbytes, d_offs, seed=9500 + fmt_id + W_K)
    w_deq = w_deq_full[:, :K]
    res_in = rng.normal(0.0, 1.0, size=(M, N)).astype(np.float32)
    x_h = x.astype(np.float16).astype(np.float64)
    w_h = w_deq.astype(np.float16).astype(np.float64)
    expected = (res_in.astype(np.float64) + x_h @ w_h.T).reshape(-1)
    gx = (N + 127) // 128
    harness = f"""
amdgpu.target<gfx11-generic> @t {{subgroup_size = 32}}
global.rodata.def @g_x = align(64) bytes("{x_raw.tobytes().hex()}")
global.rodata.def @g_w = align(64) bytes("{w_bytes.hex()}")
global.rodata.def @g_res = align(64) bytes("{res_in.tobytes().hex()}")

kernel.def target(@t) @test_kernel() {{
  %gx = index.constant {gx} : index
  %c1 = index.constant 1 : index
  %wg = index.constant 512 : index
  kernel.launch.config workgroups(%gx, %c1, %c1) workgroup_size(%wg, %c1, %c1) : index
}} launch(%out: buffer) {{
  %fmt = index.constant {fmt_id} : index
  %bb = index.constant {bbytes} : offset
  %m = index.constant {M} : index
  %k = index.constant {K} : index
  %wk = index.constant {W_K} : index
  %n = index.constant {N} : index
  %x = global.load @g_x : buffer
  %w = global.load @g_w : buffer
  %res = global.load @g_res : buffer
  template.apply<@ggml.ud.f16_af512.body_kres_persist>(%fmt, %bb, %m, %k, %wk, %n, %x, %w, %res, %out) : (index, offset, index, index, index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}
"""
    actual = run_loom(common_src + "\n" + harness, M * N, loom_run, device, sanitizer, init_buf=f"--kernel-input-buffer={M * N}xi32=0")
    if not np.all(np.isfinite(actual)):
        return False, "NaN/Inf in kres_persist output"
    diff = np.abs(actual.astype(np.float64) - expected)
    abs_norm = (np.abs(x_h) @ np.abs(w_h).T + np.abs(res_in.astype(np.float64))).reshape(-1)
    denom = np.maximum(abs_norm, 1.0)
    max_abs = float(np.max(diff))
    max_rel = float(np.max(diff / denom))
    if max_rel > 5e-4:
        idx = int(np.argmax(diff / denom))
        return False, f"max_abs={max_abs:.3e} max_rel_norm={max_rel:.3e} at {idx} (got={actual[idx]} exp={expected[idx]})"
    return True, f"max_abs={max_abs:.3e} max_rel_norm={max_rel:.3e}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify all 8 custom GGML GEMV and WMMA kernels on GPU.")
    ap.add_argument("--device", default="rdna://0")
    ap.add_argument("--loom-run", type=pathlib.Path, default=DEFAULT_LOOM_RUN)
    ap.add_argument("--sanitizer", default="all")
    args = ap.parse_args()

    common_src = collect_common_sources()
    failures = 0
    total = 0

    for fmt_id, name, gtype, bbytes, is_aff, d_offs, _ in FORMATS:
        # 1) Q8_1_x4 GEMV
        total += 1
        try:
            ok, detail = check_gemv(common_src, fmt_id, name, gtype, bbytes, is_aff, d_offs, args.loom_run, args.device, args.sanitizer)
        except Exception as e:
            ok, detail = False, str(e)
        print(f"[{'PASS' if ok else 'FAIL'}] gemv {name:8s}: {detail}")
        if not ok:
            failures += 1

        # 2) F16 WMMA store
        total += 1
        try:
            ok, detail = check_wmma(common_src, fmt_id, name, gtype, bbytes, d_offs, False, args.loom_run, args.device, args.sanitizer)
        except Exception as e:
            ok, detail = False, str(e)
        print(f"[{'PASS' if ok else 'FAIL'}] wmma {name:8s}: {detail}")
        if not ok:
            failures += 1

        # 3) F16 WMMA residual-add (test on iq4_xs and q2_k to verify both signed + affine epilogue)
        if name in ("iq4_xs", "q2_k"):
            total += 1
            try:
                ok, detail = check_wmma(common_src, fmt_id, name, gtype, bbytes, d_offs, True, args.loom_run, args.device, args.sanitizer)
            except Exception as e:
                ok, detail = False, str(e)
            print(f"[{'PASS' if ok else 'FAIL'}] wmma_res {name:4s}: {detail}")
            if not ok:
                failures += 1

    for fmt_id, name, gtype, bbytes, d_offs in WMMA_STD_FORMATS:
        total += 1
        try:
            ok, detail = check_wmma(common_src, fmt_id, name, gtype, bbytes, d_offs, False, args.loom_run, args.device, args.sanitizer)
        except Exception as e:
            ok, detail = False, str(e)
        print(f"[{'PASS' if ok else 'FAIL'}] wmma {name:8s}: {detail}")
        if not ok:
            failures += 1

    # 4) AF512 wide prefill (store, residual, f32in, and mixed-format SwiGLU pairs)
    af_cases = [
        (0, "iq4_xs",  GGMLQuantizationType.IQ4_XS,  136, (0,),     False, True),
        (0, "iq4_xs",  GGMLQuantizationType.IQ4_XS,  136, (0,),     True,  True),
        (0, "iq4_xs",  GGMLQuantizationType.IQ4_XS,  136, (0,),     True,  False),
        (1, "q3_k",    GGMLQuantizationType.Q3_K,    110, (108,),   True,  True),
        (2, "iq3_s",   GGMLQuantizationType.IQ3_S,   110, (0,),     False, True),
        (8, "q4_k",    GGMLQuantizationType.Q4_K,    144, (0, 2),   True,  True),
        (10, "q6_k",   GGMLQuantizationType.Q6_K,    210, (208,),   True,  False),
    ]
    for fid, name, gtype, bb, doffs, res, in_f16 in af_cases:
        total += 1
        tag = f"af512_{'res' if res else 'sto'}_{'f16' if in_f16 else 'f32'} {name}"
        try:
            ok, detail = check_af512(common_src, fid, name, gtype, bb, doffs, res, args.loom_run, args.device, args.sanitizer, input_f16=in_f16)
        except Exception as e:
            ok, detail = False, str(e)
        print(f"[{'PASS' if ok else 'FAIL'}] {tag:22s}: {detail}")
        if not ok:
            failures += 1

    sw_pairs = [
        ((0, "iq4_xs", GGMLQuantizationType.IQ4_XS, 136, (0,)), (2, "iq3_s", GGMLQuantizationType.IQ3_S, 110, (0,))),
        ((1, "q3_k", GGMLQuantizationType.Q3_K, 110, (108,)), (3, "iq3_xxs", GGMLQuantizationType.IQ3_XXS, 98, (0,))),
    ]
    for gs, us in sw_pairs:
        total += 1
        tag = f"af512_sw {gs[1]}+{us[1]}"
        try:
            ok, detail = check_swiglu_af512(common_src, gs, us, args.loom_run, args.device, args.sanitizer)
        except Exception as e:
            ok, detail = False, str(e)
        print(f"[{'PASS' if ok else 'FAIL'}] {tag:22s}: {detail}")
        if not ok:
            failures += 1

    # 5) Persistent 1-WG-per-N-tile kres_persist (multi-tile M, short & long K, strided w_k, tail N)
    kp_cases = [
        (0,  "iq4_xs",  GGMLQuantizationType.IQ4_XS,  136, (0,),   530,  512,  512, 135),
        (0,  "iq4_xs",  GGMLQuantizationType.IQ4_XS,  136, (0,),   1030, 4352, 4352, 130),
        (0,  "iq4_xs",  GGMLQuantizationType.IQ4_XS,  136, (0,),   530,  512, 1024, 135),
        (2,  "iq3_s",   GGMLQuantizationType.IQ3_S,   110, (0,),   530,  512,  512, 135),
        (2,  "iq3_s",   GGMLQuantizationType.IQ3_S,   110, (0,),   1030, 4352, 4352, 130),
        (3,  "iq3_xxs", GGMLQuantizationType.IQ3_XXS,  98, (0,),   530,  512,  512, 135),
        (8,  "q4_k",    GGMLQuantizationType.Q4_K,    144, (0, 2), 530,  512,  512, 135),
        (9,  "q5_k",    GGMLQuantizationType.Q5_K,    176, (0, 2), 530,  512,  512, 135),
        (10, "q6_k",    GGMLQuantizationType.Q6_K,    210, (208,), 530,  512,  512, 135),
        (1,  "q3_k",    GGMLQuantizationType.Q3_K,    110, (108,), 530,  512,  512, 135),
        (4,  "iq2_s",   GGMLQuantizationType.IQ2_S,    82, (0,),   530,  512,  512, 135),
    ]
    for fid, name, gtype, bb, doffs, M, K, WK, N in kp_cases:
        total += 1
        tag = f"kres_p {name} {M}x{K}" + (f"/{WK}" if WK != K else "")
        try:
            ok, detail = check_kres_persist(common_src, fid, name, gtype, bb, doffs, M, K, WK, N, args.loom_run, args.device, args.sanitizer)
        except Exception as e:
            ok, detail = False, str(e)
        print(f"[{'PASS' if ok else 'FAIL'}] {tag:22s}: {detail}")
        if not ok:
            failures += 1

    if failures:
        print(f"FAILED: {failures}/{total} linear kernel tests failed.", file=sys.stderr)
        return 1
    print(f"ALL {total} linear kernel tests PASSED on {args.device} (sanitizer={args.sanitizer}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
