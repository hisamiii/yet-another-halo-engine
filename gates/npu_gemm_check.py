#!/usr/bin/env python3
"""Fail-closed Stage 4 Exit Gate: End-to-end GPU GGML->BFP16 carrier + 32-core
AIE2P NPU SwiGLU -> NPU Down + GPU BF16 unpack/residual-add across ALL 12 GGML
quant formats (explicitly including IQ2_S).

For every format in {iq4_xs, q3_k, iq3_s, iq3_xxs, iq2_s, iq2_xs, iq4_nl, q2_k,
q4_k, q5_k, q6_k, q8_0}:
  1. Generates random GGML weights + F16 activations (live_rows=387 < 512 to
     verify zero-padding of inactive rows, non-zero row_start=256 on W_gate/W_up,
     non-zero k_start=256 on W_down, and non-zero initial residual).
  2. Executes GPU @gpu_pack_a_bfp16_512, @gpu_pack_w_gu_half_<fmt> (gate & up),
     and @gpu_pack_w_down_<fmt> on live rdna://0.
  3. Executes 32-core NPU @npu_sw_gate -> @npu_dn_gate on live xdna://0?columns=8
     consuming the exact GPU-packed BFP16EBS8 tensors.
  4. Executes GPU @gpu_unpack_c_down_bf16_residual_512 on live rdna://0 consuming
     the exact NPU-produced BF16 C_down tensor.
  5. Verifies against independent gguf.quants.dequantize + FP64 oracle:
       - zero NaN / Inf
       - cosine similarity >= 0.999
       - relative L2 error <= 0.05
       - auto GPU DPM before and after, zero new kernel faults in dmesg.

Exits non-zero on ANY failure (fail-closed).
"""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
from gguf.constants import GGMLQuantizationType
from gguf.quants import dequantize

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
import gen_npu_ffn as gen_npu

TOOLS = pathlib.Path("/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools")
LOOM_TEST = TOOLS / "loom-test" / "loom-test"
LOOM_BENCH = TOOLS / "loom-benchmark" / "loom-benchmark"

FMT_DIR = ROOT / "model" / "motif" / "format" / "ggml"
LIN_DIR = ROOT / "model" / "motif" / "linear" / "ggml"
HRX_FMT_DIR = ROOT / "model" / "hrx_lib" / "motif" / "format" / "ggml"
CARRIER_LOOM = ROOT / "model" / "kernel" / "npu" / "gpu_bfp16_carrier.loom"

# All 12 GGML quant formats used by Qwen3.8-27B-UD-IQ4_XS (including IQ2_S).
ALL_FORMATS = [
    ("iq4_xs",  GGMLQuantizationType.IQ4_XS,  136, (0,)),
    ("q3_k",    GGMLQuantizationType.Q3_K,    110, (108,)),
    ("iq3_s",   GGMLQuantizationType.IQ3_S,   110, (0,)),
    ("iq3_xxs", GGMLQuantizationType.IQ3_XXS,  98, (0,)),
    ("iq2_s",   GGMLQuantizationType.IQ2_S,    82, (0,)),
    ("iq2_xs",  GGMLQuantizationType.IQ2_XS,   74, (0,)),
    ("iq4_nl",  GGMLQuantizationType.IQ4_NL,  144, None),
    ("q2_k",    GGMLQuantizationType.Q2_K,     84, (80, 82)),
    ("q4_k",    GGMLQuantizationType.Q4_K,    144, (0, 2)),
    ("q5_k",    GGMLQuantizationType.Q5_K,    176, (0, 2)),
    ("q6_k",    GGMLQuantizationType.Q6_K,    210, (208,)),
    ("q8_0",    GGMLQuantizationType.Q8_0,    272, "q8_0"),
]


def read_gpu_dpm() -> str:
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


def make_weight_matrix(
    n_rows: int, k: int, gguf_type: GGMLQuantizationType, block_bytes: int, d_offsets, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw uint8 aligned to 4B, dequantized f32 [n_rows, k])."""
    rng = np.random.default_rng(seed)
    n_blocks = n_rows * (k // 256)
    raw = rng.integers(0, 256, size=(n_blocks, block_bytes), dtype=np.uint8)
    # Realistic LLM weight scale (~0.02-0.06 std) across all 12 quant code ranges.
    scale_mag = {
        GGMLQuantizationType.IQ4_XS: 0.0005,
        GGMLQuantizationType.IQ4_NL: 0.001,
        GGMLQuantizationType.Q8_0: 0.001,
        GGMLQuantizationType.Q6_K: 0.0015,
        GGMLQuantizationType.Q5_K: 0.002,
        GGMLQuantizationType.Q4_K: 0.003,
        GGMLQuantizationType.Q3_K: 0.004,
        GGMLQuantizationType.Q2_K: 0.005,
        GGMLQuantizationType.IQ3_S: 0.002,
        GGMLQuantizationType.IQ3_XXS: 0.002,
        GGMLQuantizationType.IQ2_S: 0.002,
        GGMLQuantizationType.IQ2_XS: 0.002,
    }.get(gguf_type, 0.002)
    scales = rng.uniform(-scale_mag, scale_mag, size=(n_blocks, 8)).astype(np.float16)
    if d_offsets is None:
        for bi in range(n_blocks):
            for sb in range(8):
                raw[bi, sb * 18 : sb * 18 + 2] = np.frombuffer(scales[bi, sb].tobytes(), dtype=np.uint8)
    elif d_offsets == "q8_0":
        for bi in range(n_blocks):
            for sb in range(8):
                raw[bi, sb * 34 : sb * 34 + 2] = np.frombuffer(scales[bi, sb].tobytes(), dtype=np.uint8)
    else:
        for bi in range(n_blocks):
            for oi, off in enumerate(d_offsets):
                raw[bi, off : off + 2] = np.frombuffer(scales[bi, oi].tobytes(), dtype=np.uint8)
    w_f32 = dequantize(raw.reshape(-1), gguf_type).astype(np.float32).reshape(n_rows, k)
    assert np.all(np.isfinite(w_f32)), "non-finite weight reference"
    flat = raw.reshape(-1)
    pad = (-flat.size) % 4
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
    return flat, w_f32


def collect_gpu_carrier_sources() -> str:
    files = [
        HRX_FMT_DIR / "q4_k.loom",
        HRX_FMT_DIR / "q5_k.loom",
        HRX_FMT_DIR / "q6_k.loom",
        FMT_DIR / "iq_common.loom",
        FMT_DIR / "iq4_xs.loom",
        FMT_DIR / "q3_k.loom",
        FMT_DIR / "iq3_s.loom",
        FMT_DIR / "iq3_xxs.loom",
        FMT_DIR / "iq2_s.loom",
        FMT_DIR / "iq2_xs.loom",
        FMT_DIR / "iq4_nl_chunk16.loom",
        FMT_DIR / "q2_k.loom",
        LIN_DIR / "ud_f16_wmma.loom",
        CARRIER_LOOM,
    ]
    raw = "\n\n".join(p.read_text() for p in files)
    defined_funcs = set(re.findall(r"func\.def\b[^@]*(@[\w.]+)", raw))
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


def run_loom_test(loom_path: pathlib.Path, device: str, out_root: pathlib.Path, timeout: float = 120.0) -> None:
    r = subprocess.run(
        [
            str(LOOM_TEST),
            f"--device={device}",
            f"--file-output-root={out_root}",
            str(loom_path),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if r.returncode != 0:
        raise RuntimeError(
            f"loom-test failed ({r.returncode}) on {device} for {loom_path}:\n"
            f"STDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-3000:]}"
        )


def find_single_npy(root: pathlib.Path, filename: str) -> pathlib.Path:
    hits = list(root.rglob(filename))
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 {filename} under {root}, found {len(hits)}: {hits}")
    return hits[0]


def verify_format(
    fmt_name: str,
    gguf_type: GGMLQuantizationType,
    block_bytes: int,
    d_offsets,
    gpu_src: str,
    npu_src: str,
    work: pathlib.Path,
    seed: int,
) -> tuple[float, float, float]:
    M = 512
    live_rows = 387
    K = 256
    I_npu = 1024
    N_out = 512
    row_start = 256
    gu_total_rows = row_start + I_npu  # 1280
    k_start = 256
    dn_total_k = k_start + I_npu  # 1280

    rng = np.random.default_rng(seed)
    X_f16 = (rng.standard_normal((live_rows, K)) * 0.4).astype(np.float16)
    res0 = (rng.standard_normal((live_rows, N_out)) * 0.25).astype(np.float32)

    wg_raw, wg_f32 = make_weight_matrix(gu_total_rows, K, gguf_type, block_bytes, d_offsets, seed + 1)
    wu_raw, wu_f32 = make_weight_matrix(gu_total_rows, K, gguf_type, block_bytes, d_offsets, seed + 2)
    wd_raw, wd_f32 = make_weight_matrix(N_out, dn_total_k, gguf_type, block_bytes, d_offsets, seed + 3)

    # Independent FP64 oracle over the exact sliced ranges
    X64 = X_f16.astype(np.float64)
    Wg64 = wg_f32[row_start : row_start + I_npu, :].astype(np.float64)
    Wu64 = wu_f32[row_start : row_start + I_npu, :].astype(np.float64)
    Wd64 = wd_f32[:, k_start : k_start + I_npu].astype(np.float64)
    g64 = X64 @ Wg64.T
    u64 = X64 @ Wu64.T
    h64 = 0.5 * g64 * (1.0 + np.tanh(0.5 * g64)) * u64
    ref = res0.astype(np.float64) + h64 @ Wd64.T

    fdir = work / fmt_name
    fdir.mkdir(parents=True, exist_ok=True)
    ctrl_arr = np.array([live_rows], dtype=np.int32)
    mp_x = ((live_rows + 15) // 16) * 16
    x_pad = np.zeros((mp_x, K), dtype=np.float16)
    x_pad[:live_rows, :] = X_f16
    x_tiled = x_pad.reshape(mp_x // 16, 16, K // 16, 16).transpose(0, 2, 1, 3).copy()
    np.save(fdir / "ctrl.npy", ctrl_arr)
    np.save(fdir / "x_f16.npy", x_tiled.view(np.uint16).reshape(-1).view(np.int32))
    np.save(fdir / "wg_raw.npy", wg_raw.view(np.int32))
    np.save(fdir / "wu_raw.npy", wu_raw.view(np.int32))
    np.save(fdir / "wd_raw.npy", wd_raw.view(np.int32))
    np.save(fdir / "res0.npy", res0.view(np.int32).reshape(-1))

    a_i32 = (M * K * 9 // 8) // 4
    wgu_i32 = (2 * I_npu * K * 9 // 8) // 4
    h_i32 = (M * I_npu * 9 // 8) // 4
    wdn_i32 = (N_out * I_npu * 9 // 8) // 4
    c_i32 = (2 * M * N_out * 2) // 4
    res_i32 = live_rows * N_out

    # Step 1: GPU pack A, W_gu (gate + up), W_down
    gpu_pack_loom = fdir / "gpu_pack.loom"
    gpu_pack_loom.write_text(
        gpu_src
        + f"""
check.case public @pack_{fmt_name} {{
  %ctrl = check.file.read.npy path("{fdir / 'ctrl.npy'}") : tensor<1xi32>
  %x = check.file.read.npy path("{fdir / 'x_f16.npy'}") : tensor<{x_tiled.size // 2}xi32>
  %wg = check.file.read.npy path("{fdir / 'wg_raw.npy'}") : tensor<{wg_raw.size // 4}xi32>
  %wu = check.file.read.npy path("{fdir / 'wu_raw.npy'}") : tensor<{wu_raw.size // 4}xi32>
  %wd = check.file.read.npy path("{fdir / 'wd_raw.npy'}") : tensor<{wd_raw.size // 4}xi32>
  %a_out = check.generate.fill value(0) : tensor<{a_i32}xi32>
  %wgu_out = check.generate.fill value(0) : tensor<{wgu_i32}xi32>
  %wdn_out = check.generate.fill value(0) : tensor<{wdn_i32}xi32>
  %cK = check.literal value({K}) : index
  %cI = check.literal value({I_npu}) : index
  %cN = check.literal value({N_out}) : index
  %cRowStart = check.literal value({row_start}) : index
  %cKTotal = check.literal value({dn_total_k}) : index
  %cKStart = check.literal value({k_start}) : index
  %c0 = check.literal value(0) : index
  %c1 = check.literal value(1) : index
  kernel.launch @gpu_pack_a_bfp16_512[%cK](%ctrl, %cK, %x, %a_out) : [index](tensor<1xi32>, index, tensor<{x_tiled.size // 2}xi32>, tensor<{a_i32}xi32>)
  kernel.launch @gpu_pack_w_gu_half_{fmt_name}[%cK, %cI](%cK, %cI, %cRowStart, %c0, %wg, %wgu_out) : [index, index](index, index, index, index, tensor<{wg_raw.size // 4}xi32>, tensor<{wgu_i32}xi32>)
  kernel.launch @gpu_pack_w_gu_half_{fmt_name}[%cK, %cI](%cK, %cI, %cRowStart, %c1, %wu, %wgu_out) : [index, index](index, index, index, index, tensor<{wu_raw.size // 4}xi32>, tensor<{wgu_i32}xi32>)
  kernel.launch @gpu_pack_w_down_{fmt_name}[%cI, %cN](%cKTotal, %cKStart, %cI, %cN, %wd, %wdn_out) : [index, index](index, index, index, index, tensor<{wd_raw.size // 4}xi32>, tensor<{wdn_i32}xi32>)
  check.file.write.npy value(%a_out) path("a_packed.npy") mode(always) : tensor<{a_i32}xi32>
  check.file.write.npy value(%wgu_out) path("wgu_packed.npy") mode(always) : tensor<{wgu_i32}xi32>
  check.file.write.npy value(%wdn_out) path("wdn_packed.npy") mode(always) : tensor<{wdn_i32}xi32>
  check.return
}}
"""
    )
    pack_out = fdir / "out_pack"
    run_loom_test(gpu_pack_loom, "rdna://0", pack_out)
    a_npy = find_single_npy(pack_out, "a_packed.npy")
    wgu_npy = find_single_npy(pack_out, "wgu_packed.npy")
    wdn_npy = find_single_npy(pack_out, "wdn_packed.npy")

    # Step 2a: 32-core NPU SwiGLU (h_tk512=True) -> H directly in TK=512 Down layout (zero repack!)
    npu_sw_loom = fdir / "npu_sw.loom"
    npu_sw_loom.write_text(
        npu_src
        + f"""
check.case public @npu_sw_{fmt_name} {{
  %a = check.file.read.npy path("{a_npy}") : tensor<{a_i32}xi32>
  %wgu = check.file.read.npy path("{wgu_npy}") : tensor<{wgu_i32}xi32>
  %h = check.generate.fill value(0) : tensor<{h_i32}xi32>
  kernel.launch @npu_sw_gate(%a, %wgu, %h) : (tensor<{a_i32}xi32>, tensor<{wgu_i32}xi32>, tensor<{h_i32}xi32>)
  check.file.write.npy value(%h) path("h_tk512.npy") mode(always) : tensor<{h_i32}xi32>
  check.return
}}
"""
    )
    run_loom_test(npu_sw_loom, "xdna://0?columns=8", fdir / "out_npu_sw")
    h_npy = find_single_npy(fdir / "out_npu_sw", "h_tk512.npy")

    # Step 2b: 32-core NPU Down (TK=512, tn=32)
    npu_dn_loom = fdir / "npu_dn.loom"
    npu_dn_loom.write_text(
        npu_src
        + f"""
check.case public @npu_dn_{fmt_name} {{
  %h = check.file.read.npy path("{h_npy}") : tensor<{h_i32}xi32>
  %wdn = check.file.read.npy path("{wdn_npy}") : tensor<{wdn_i32}xi32>
  %c = check.generate.fill value(0) : tensor<{c_i32}xi32>
  kernel.launch @npu_dn_gate(%h, %wdn, %c) : (tensor<{h_i32}xi32>, tensor<{wdn_i32}xi32>, tensor<{c_i32}xi32>)
  check.file.write.npy value(%c) path("c_npu.npy") mode(always) : tensor<{c_i32}xi32>
  check.return
}}
"""
    )
    npu_out = fdir / "out_npu"
    run_loom_test(npu_dn_loom, "xdna://0?columns=8", npu_out)
    c_npy = find_single_npy(npu_out, "c_npu.npy")

    # Step 3: GPU unpack C_down (BF16) + residual-add into res0
    gpu_unpack_loom = fdir / "gpu_unpack.loom"
    gpu_unpack_loom.write_text(
        gpu_src
        + f"""
check.case public @unpack_{fmt_name} {{
  %ctrl = check.file.read.npy path("{fdir / 'ctrl.npy'}") : tensor<1xi32>
  %c = check.file.read.npy path("{c_npy}") : tensor<{c_i32}xi32>
  %res = check.file.read.npy path("{fdir / 'res0.npy'}") : tensor<{res_i32}xi32>
  %cN = check.literal value({N_out}) : index
  kernel.launch @gpu_unpack_c_down_bf16_residual_512[%cN](%ctrl, %cN, %c, %res) : [index](tensor<1xi32>, index, tensor<{c_i32}xi32>, tensor<{res_i32}xi32>)
  check.file.write.npy value(%res) path("res_out.npy") mode(always) : tensor<{res_i32}xi32>
  check.return
}}
"""
    )
    unpack_out = fdir / "out_unpack"
    run_loom_test(gpu_unpack_loom, "rdna://0", unpack_out)
    res_npy = find_single_npy(unpack_out, "res_out.npy")

    got = np.load(res_npy).view(np.float32).reshape(live_rows, N_out).astype(np.float64)
    if not np.all(np.isfinite(got)):
        raise RuntimeError(f"FAIL {fmt_name}: non-finite values in GPU+NPU output!")
    cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-30))
    rel_l2 = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-30))
    max_abs = float(np.max(np.abs(got - ref)))
    if cos < 0.999 or rel_l2 > 0.05:
        raise RuntimeError(
            f"FAIL {fmt_name}: cos={cos:.6f} (min 0.999), rel_l2={rel_l2:.5f} (max 0.05), max_abs={max_abs:.5f}"
        )
    # Step 4: Also verify 1-batch Phase-1 NPU projection (gpu_pack_w_p1 -> npu_p1_gate -> gpu_unpack_c_bf16_f32_512)
    K_p1 = 512
    row_start_p1 = 512
    X_p1_f16 = (rng.standard_normal((live_rows, K_p1)) * 0.4).astype(np.float16)
    wp1_raw, wp1_f32 = make_weight_matrix(row_start_p1 + N_out, K_p1, gguf_type, block_bytes, d_offsets, seed + 4)
    ref_p1 = X_p1_f16.astype(np.float64) @ wp1_f32[row_start_p1 : row_start_p1 + N_out, :].astype(np.float64).T
    xp1_pad = np.zeros((mp_x, K_p1), dtype=np.float16)
    xp1_pad[:live_rows, :] = X_p1_f16
    xp1_tiled = xp1_pad.reshape(mp_x // 16, 16, K_p1 // 16, 16).transpose(0, 2, 1, 3).copy()
    np.save(fdir / "x_p1.npy", xp1_tiled.view(np.uint16).reshape(-1).view(np.int32))
    np.save(fdir / "wp1_raw.npy", wp1_raw.view(np.int32))
    a_p1_i32 = (M * K_p1 * 9 // 8) // 4
    wp1_i32 = (N_out * K_p1 * 9 // 8) // 4
    c_p1_i32 = (M * N_out * 2) // 4
    io_p1_i32 = a_p1_i32 + c_p1_i32
    p1_pack_loom = fdir / "gpu_pack_p1.loom"
    p1_pack_loom.write_text(
        gpu_src
        + f"""
check.case public @pack_p1_{fmt_name} {{
  %ctrl = check.file.read.npy path("{fdir / 'ctrl.npy'}") : tensor<1xi32>
  %x = check.file.read.npy path("{fdir / 'x_p1.npy'}") : tensor<{xp1_tiled.size // 2}xi32>
  %w = check.file.read.npy path("{fdir / 'wp1_raw.npy'}") : tensor<{wp1_raw.size // 4}xi32>
  %a = check.generate.fill value(0) : tensor<{a_p1_i32}xi32>
  %wo = check.generate.fill value(0) : tensor<{wp1_i32}xi32>
  %cK = check.literal value({K_p1}) : index
  %cN = check.literal value({N_out}) : index
  %cRS = check.literal value({row_start_p1}) : index
  kernel.launch @gpu_pack_a_bfp16_tk512_512[%cK](%ctrl, %cK, %x, %a) : [index](tensor<1xi32>, index, tensor<{xp1_tiled.size // 2}xi32>, tensor<{a_p1_i32}xi32>)
  kernel.launch @gpu_pack_w_p1_{fmt_name}[%cK, %cN](%cK, %cN, %cRS, %w, %wo) : [index, index](index, index, index, tensor<{wp1_raw.size // 4}xi32>, tensor<{wp1_i32}xi32>)
  check.file.write.npy value(%a) path("a_p1.npy") mode(always) : tensor<{a_p1_i32}xi32>
  check.file.write.npy value(%wo) path("w_p1.npy") mode(always) : tensor<{wp1_i32}xi32>
  check.return
}}
"""
    )
    run_loom_test(p1_pack_loom, "rdna://0", fdir / "out_p1_pack")
    a_p1 = np.load(find_single_npy(fdir / "out_p1_pack", "a_p1.npy"))
    w_p1_npy = find_single_npy(fdir / "out_p1_pack", "w_p1.npy")
    np.save(fdir / "io_p1.npy", np.concatenate([a_p1, np.zeros(c_p1_i32, dtype=np.int32)]))
    p1_npu_loom = fdir / "npu_p1.loom"
    p1_npu_loom.write_text(
        npu_src
        + f"""
check.case public @npu_p1_{fmt_name} {{
  %io = check.file.read.npy path("{fdir / 'io_p1.npy'}") : tensor<{io_p1_i32}xi32>
  %w = check.file.read.npy path("{w_p1_npy}") : tensor<{wp1_i32}xi32>
  kernel.launch @npu_p1_gate(%io, %w, %io) : (tensor<{io_p1_i32}xi32>, tensor<{wp1_i32}xi32>, tensor<{io_p1_i32}xi32>)
  check.file.write.npy value(%io) path("io_p1_out.npy") mode(always) : tensor<{io_p1_i32}xi32>
  check.return
}}
"""
    )
    run_loom_test(p1_npu_loom, "xdna://0?columns=8", fdir / "out_p1_npu")
    c_p1 = np.load(find_single_npy(fdir / "out_p1_npu", "io_p1_out.npy"))[a_p1_i32:]
    np.save(fdir / "c_p1.npy", c_p1)
    p1_unp_loom = fdir / "gpu_unp_p1.loom"
    p1_unp_loom.write_text(
        gpu_src
        + f"""
check.case public @unp_p1_{fmt_name} {{
  %ctrl = check.file.read.npy path("{fdir / 'ctrl.npy'}") : tensor<1xi32>
  %c = check.file.read.npy path("{fdir / 'c_p1.npy'}") : tensor<{c_p1_i32}xi32>
  %dst = check.generate.fill value(0) : tensor<{res_i32}xi32>
  %cN = check.literal value({N_out}) : index
  kernel.launch @gpu_unpack_c_bf16_f32_512[%cN](%ctrl, %cN, %c, %dst) : [index](tensor<1xi32>, index, tensor<{c_p1_i32}xi32>, tensor<{res_i32}xi32>)
  check.file.write.npy value(%dst) path("dst_p1.npy") mode(always) : tensor<{res_i32}xi32>
  check.return
}}
"""
    )
    run_loom_test(p1_unp_loom, "rdna://0", fdir / "out_p1_unp")
    got_p1 = np.load(find_single_npy(fdir / "out_p1_unp", "dst_p1.npy")).view(np.float32).reshape(live_rows, N_out).astype(np.float64)
    if not np.all(np.isfinite(got_p1)):
        raise RuntimeError(f"FAIL {fmt_name} (p1): non-finite values in Phase-1 NPU output!")
    cos_p1 = float(np.dot(got_p1.ravel(), ref_p1.ravel()) / (np.linalg.norm(got_p1) * np.linalg.norm(ref_p1) + 1e-30))
    rel_l2_p1 = float(np.linalg.norm(got_p1 - ref_p1) / (np.linalg.norm(ref_p1) + 1e-30))
    if cos_p1 < 0.9995 or rel_l2_p1 > 0.03:
        raise RuntimeError(
            f"FAIL {fmt_name} (p1): cos={cos_p1:.6f} (min 0.9995), rel_l2={rel_l2_p1:.5f} (max 0.03)"
        )
    return min(cos, cos_p1), max(rel_l2, rel_l2_p1), max_abs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", nargs="*", help="Subset of format names (default: all 12)")
    args = ap.parse_args()

    dpm_before = read_gpu_dpm()
    if dpm_before != "auto":
        print(f"FAIL: GPU DPM before gate is '{dpm_before}', expected 'auto'", file=sys.stderr)
        return 1
    dmesg_before = read_dmesg_error_count()

    selected = ALL_FORMATS
    if args.formats:
        want = set(args.formats)
        selected = [f for f in ALL_FORMATS if f[0] in want]
        if len(selected) != len(want):
            print(f"FAIL: unknown format in {args.formats}", file=sys.stderr)
            return 1

    gpu_src = collect_gpu_carrier_sources()
    npu_sw = gen_npu.emit_npu_gemm_module(
        "npu_sw_gate", "swiglu", M=512, K=256, N=1024, tk=256, ert_egress=False, h_tk512=True
    )
    npu_dn = gen_npu.emit_npu_gemm_module(
        "npu_dn_gate", "down", M=512, K=1024, N=512, tk=512, ert_egress=True
    )
    npu_p1 = gen_npu.emit_npu_gemm_module(
        "npu_p1_gate", "proj", M=512, K=512, N=512, tk=512, c_byte_offset=512 * 512 * 9 // 8, ert_egress=True
    )
    npu_src = npu_sw + "\n" + npu_dn + "\n" + npu_p1

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="yah_npu_gemm_gate_") as td:
        work = pathlib.Path(td)
        for idx, (fname, gtype, bb, doffs) in enumerate(selected):
            ft0 = time.monotonic()
            cos, rel_l2, max_abs = verify_format(
                fname, gtype, bb, doffs, gpu_src, npu_src, work, seed=1000 + idx * 17
            )
            dt = time.monotonic() - ft0
            print(
                f"PASS {fname:8s}  cos={cos:.6f}  rel_l2={rel_l2:.5f}  max_abs={max_abs:.5f}  ({dt:.1f}s)",
                flush=True,
            )

    dpm_after = read_gpu_dpm()
    if dpm_after != "auto":
        print(f"FAIL: GPU DPM after gate is '{dpm_after}', expected 'auto'", file=sys.stderr)
        return 1
    dmesg_after = read_dmesg_error_count()
    if dmesg_before is not None and dmesg_after is not None and dmesg_after > dmesg_before:
        print(f"FAIL: new kernel faults in dmesg ({dmesg_before} -> {dmesg_after})", file=sys.stderr)
        return 1

    print(
        f"\nnpu_gemm_check: PASS ({len(selected)}/12 formats verified end-to-end GPU->NPU(32-core)->GPU, "
        f"DPM=auto, dmesg_errs={dmesg_after}, total={time.monotonic() - t0:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
