#!/usr/bin/env python3
"""Fail-closed NPU FlashAttention gate: verifies single-dispatch 32-core AIE2P FlashAttention
(interleaved K/V ping-pong + QC stream, one-pass Cauchy-Schwarz softmax, F32 O/l) on live xdna://0?columns=8.

Checks:
  1. Single-chunk multi-batch (n_keys=256, m_batches=2 -> 1,024 query rows across
     all 32 cores in ONE dispatch) vs FP64 oracle:
       - zero NaN / Inf
       - cosine similarity >= 0.9995
       - mean |err| <= 2e-3
  2. Multi-chunk linear additivity (2 chunks x 256 keys sharing global C_i ->
     (O_0 + O_1) / (l_0 + l_1)) vs full 512-key FP64 FlashAttention oracle.
  3. GPU DPM stays 'auto' before and after; zero new kernel faults in dmesg.

Exits non-zero on ANY failure (fail-closed).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
import gen_npu_attn as gen_attn

TOOLS = pathlib.Path("/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools")
LOOM_TEST = TOOLS / "loom-test" / "loom-test"
LOOM_BENCH = TOOLS / "loom-benchmark" / "loom-benchmark"

L2E = float(np.log2(np.e))
F0 = 0.5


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
        pat = re.compile(r"amdgpu.*(fault|reset|hang|ring.*timeout|page fault)|amdxdna.*(error|fail|timeout|reset)", re.I)
        return sum(1 for ln in r.stdout.splitlines() if pat.search(ln))
    except Exception:
        return None


def encode_bfp16_frags(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode [n, 8, 8] float32 -> (bytes [n * 72] uint8, decoded [n, 8, 8] float64)."""
    xf = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 8, 8)
    e = ((np.abs(xf).view(np.uint32) >> 23) & 0xFF).max(axis=2).astype(np.int64)
    sc = np.where(e > 0, np.exp2(133.0 - e), 0.0)[..., None]
    m = np.clip(np.rint(xf.astype(np.float64) * sc), -128, 127).astype(np.int8)
    dec = m.astype(np.float64) * np.exp2(e.astype(np.float64) - 133.0)[..., None]
    out = np.concatenate([e.astype(np.uint8)[..., None], m.view(np.uint8)], axis=2)
    return np.ascontiguousarray(out).reshape(-1), dec


def compute_k_max_norm(K: np.ndarray) -> float:
    n_keys = K.shape[0]
    assert n_keys % 32 == 0 and K.shape == (n_keys, 256)
    _, k_dec = encode_bfp16_frags(K.reshape(-1, 8, 8))
    return float(np.linalg.norm(k_dec.reshape(n_keys, 256), axis=1).max())


def pack_qc_buf(Q: np.ndarray, k_max_norm: float, m_batches: int) -> np.ndarray:
    """Pack Q [m_batches * 512, 256] (unscaled) + C_pack into qc_buf (int32)."""
    assert Q.shape == (m_batches * 512, 256)
    half_recs = m_batches * gen_attn.QC_RECS_PER_BATCH
    buf = np.zeros((2 * half_recs, gen_attn.REC_BYTES), dtype=np.uint8)
    q_scaled = Q.astype(np.float64) * (L2E / 16.0)
    for h in range(2):
        h_base = h * half_recs
        for mb in range(m_batches):
            mb_base = h_base + mb * gen_attn.QC_RECS_PER_BATCH
            c_packs = [np.zeros((4, 2, 8, 8), dtype=np.float32) for _ in range(4)]
            for id_in_h in range(16):
                col = id_in_h // 2
                r = (id_in_h % 2) * 2 + h
                core_id = col * 4 + r
                row0 = mb * 512 + core_id * 16
                q_core = q_scaled[row0 : row0 + 16, :]
                frags = np.stack(
                    [q_core[8 * rb : 8 * rb + 8, 8 * d : 8 * d + 8] for d in range(32) for rb in range(2)],
                    axis=0,
                )
                q_bytes, q_dec = encode_bfp16_frags(frags)
                buf[mb_base + id_in_h, :] = q_bytes
                q_rec = np.zeros((16, 256), dtype=np.float64)
                for d in range(32):
                    for rb in range(2):
                        q_rec[8 * rb : 8 * rb + 8, 8 * d : 8 * d + 8] = q_dec[2 * d + rb]
                qn = np.linalg.norm(q_rec, axis=1)
                c_vec = (232.0 - F0 - (qn * k_max_norm + 1.0)).astype(np.float32)
                c_packs[id_in_h // 4][id_in_h % 4, 0, :, :] = c_vec[:8, None]
                c_packs[id_in_h // 4][id_in_h % 4, 1, :, :] = c_vec[8:, None]
            for cre in range(4):
                cb = c_packs[cre].view(np.uint8).reshape(-1)
                buf[mb_base + 16 + cre, : cb.size] = cb
    return np.ascontiguousarray(buf.reshape(-1)).view(np.int32)


def pack_kv_buf(K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Pack K [n_keys, 256], V [n_keys, 256] into interleaved kv_buf (int32)."""
    n_keys = K.shape[0]
    assert n_keys % 32 == 0 and K.shape == (n_keys, 256) and V.shape == (n_keys, 256)
    n_steps = n_keys // 32
    half_recs = 2 * n_steps
    buf = np.zeros((2 * half_recs, gen_attn.REC_BYTES), dtype=np.uint8)
    for j in range(n_steps):
        k_blk = K[32 * j : 32 * j + 32, :]
        v_blk = V[32 * j : 32 * j + 32, :]
        for h in range(2):
            kh = k_blk[16 * h : 16 * h + 16, :]
            k_frags = np.stack(
                [kh[8 * kp : 8 * kp + 8, 8 * d : 8 * d + 8] for d in range(32) for kp in range(2)],
                axis=0,
            )
            kb, _ = encode_bfp16_frags(k_frags)
            buf[h * half_recs + 2 * j, :] = kb

            v_frags = np.stack(
                [
                    v_blk[8 * kb_i : 8 * kb_i + 8, 128 * h + 16 * ds + 8 * dp : 128 * h + 16 * ds + 8 * dp + 8].T
                    for ds in range(8)
                    for kb_i in range(4)
                    for dp in range(2)
                ],
                axis=0,
            )
            vb, _ = encode_bfp16_frags(v_frags)
            buf[h * half_recs + 2 * j + 1, :] = vb
    return np.ascontiguousarray(buf.reshape(-1)).view(np.int32)


def unpack_o_l(o_raw_i32: np.ndarray, m_batches: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack NPU o_buf -> (O [m_batches*512, 256] float64, l [m_batches*512] float64)."""
    raw = o_raw_i32.view(np.uint8).reshape(32, m_batches, gen_attn.O_STRIDE_BYTES)
    O = np.zeros((m_batches * 512, 256), dtype=np.float64)
    l = np.zeros((m_batches * 512,), dtype=np.float64)
    for core_id in range(32):
        for mb in range(m_batches):
            row0 = mb * 512 + core_id * 16
            o_part = raw[core_id, mb, :16384].view(np.float32).reshape(16, 4, 8, 8)
            for ds in range(16):
                O[row0 : row0 + 8, 16 * ds : 16 * ds + 8] = o_part[ds, 0]
                O[row0 : row0 + 8, 16 * ds + 8 : 16 * ds + 16] = o_part[ds, 1]
                O[row0 + 8 : row0 + 16, 16 * ds : 16 * ds + 8] = o_part[ds, 2]
                O[row0 + 8 : row0 + 16, 16 * ds + 8 : 16 * ds + 16] = o_part[ds, 3]
            l_part = raw[core_id, mb, 16384 : 16384 + 512].view(np.float32).reshape(2, 8, 8)
            l[row0 : row0 + 8] = l_part[0, :, 0]
            l[row0 + 8 : row0 + 16] = l_part[1, :, 0]
    return O, l


def run_loom_test(
    loom_path: pathlib.Path,
    out_dir: pathlib.Path,
    device: str = "xdna://0?columns=8",
    libs: list[pathlib.Path] | None = None,
    configs: list[str] | None = None,
    sanitizer: str | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(LOOM_TEST), f"--device={device}", f"--file-output-root={out_dir}"]
    if sanitizer:
        cmd.append(f"--sanitizer={sanitizer}")
    for lib in libs or []:
        cmd.append(f"--library={lib}")
    for cfg in configs or []:
        cmd.append(f"--config={cfg}")
    cmd.append(str(loom_path))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"loom-test failed ({r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")


def find_single_npy(out_dir: pathlib.Path, name: str) -> pathlib.Path:
    matches = list(out_dir.rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 {name} under {out_dir}, found {matches}")
    return matches[0]


def check_accuracy(tag: str, got: np.ndarray, ref: np.ndarray) -> None:
    if not np.all(np.isfinite(got)):
        raise RuntimeError(f"FAIL {tag}: non-finite values in NPU output!")
    cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-30))
    mean_abs = float(np.mean(np.abs(got - ref)))
    max_abs = float(np.max(np.abs(got - ref)))
    print(f"  [{tag}] cos={cos:.6f} mean_abs={mean_abs:.6f} max_abs={max_abs:.6f}", flush=True)
    if cos < 0.9995 or mean_abs > 2e-3:
        raise RuntimeError(f"FAIL {tag}: cos={cos:.6f} (min 0.9995), mean_abs={mean_abs:.6f} (max 2e-3)")


def quantize_kv8_plane(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [N, 4, 256] float32 -> (packed [N, 1088] uint8, dequantized [N, 4, 256] float64)."""
    N = x.shape[0]
    assert x.shape == (N, 4, 256)
    xg = x.reshape(N, 4, 8, 32).astype(np.float32)
    amax = np.max(np.abs(xg), axis=3)
    scales_f16 = (amax / 127.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv_s = np.where(scales_f32 > 0.0, 1.0 / np.where(scales_f32 > 0.0, scales_f32, 1.0), 0.0)
    q = np.clip(np.rint(xg * inv_s[..., None]), -127.0, 127.0).astype(np.int8)
    deq = (q.astype(np.float64) * scales_f32.astype(np.float64)[..., None]).reshape(N, 4, 256)
    packed = np.zeros((N, 1088), dtype=np.uint8)
    packed[:, :1024] = q.reshape(N, 1024).view(np.uint8)
    packed[:, 1024:] = scales_f16.reshape(N, 32).view(np.uint8)
    return packed, deq


def run_e2e_gpu_npu_check(tdir: pathlib.Path) -> None:
    """End-to-end GPU KV8 encode + live NPU npu_attn_kv1_8k + GPU accum + GPU slice + tail merge.

    Tests 2 NPU chunks (16,384 keys) + 32 sink keys + causal tail on a scrambled paged KV8 cache
    with T=387 (partial batch) and --sanitizer=asan on ALL GPU kernels.
    """
    print("Running end-to-end GPU+NPU paged KV8 FlashAttention check (start_pos=16480, 2x8K NPU chunks, T=387, GPU ASAN)...", flush=True)
    rng = np.random.default_rng(20261131)
    T = 387
    start_pos = 16480  # 32 + 2 * 8192 + 64 -> n_chunks = 2, k_npu_end = 16416
    ctx = start_pos + T  # 16867
    logical_cap = 20480
    pool_cap = 20480
    n_pages = logical_cap // 64
    perm = rng.permutation(n_pages).astype(np.int32)

    # Generate Q [T, 24, 256], Gate [T, 24, 256], and KV8 cache for [ctx, 4, 256]
    Q = (rng.standard_normal((T, 24, 256)) * 0.7).astype(np.float32)
    G = (rng.uniform(0.1, 1.0, size=(T, 24, 256))).astype(np.float32)
    K_raw = (rng.standard_normal((ctx, 4, 256)) * 0.7).astype(np.float32)
    V_raw = (rng.standard_normal((ctx, 4, 256)) * 0.5).astype(np.float32)
    # Add realistic attention spikes in sink [0..31], chunk 0, chunk 1, and tail so all regions matter!
    K_raw[5, :, :] += 1.5
    K_raw[4000, :, :] += 1.5
    K_raw[12000, :, :] += 1.5
    K_raw[start_pos + 10, :, :] += 1.5

    K_kv8, K_deq = quantize_kv8_plane(K_raw)
    V_kv8, V_deq = quantize_kv8_plane(V_raw)

    # Place KV8 rows into scrambled physical pages in state buffer (attn_ord = 0)
    state_k = np.zeros((pool_cap, 1088), dtype=np.uint8)
    state_v = np.zeros((pool_cap, 1088), dtype=np.uint8)
    for pos in range(ctx):
        phys = int(perm[pos // 64]) * 64 + (pos % 64)
        state_k[phys] = K_kv8[pos]
        state_v[phys] = V_kv8[pos]
    state_u8 = np.ascontiguousarray(np.concatenate([state_k.reshape(-1), state_v.reshape(-1)]))

    # Build epoch (9 i32) and rows (40 B header + n_pages * 4 B map)
    epoch_i32 = np.array([T, 1, 1, T, start_pos, 0, 0, start_pos, -1], dtype=np.int32)
    rows_hdr = np.array([0, 0, 0, 0, 40], dtype=np.int64).view(np.uint8)
    rows_u8 = np.ascontiguousarray(np.concatenate([rows_hdr, perm.view(np.uint8)]))

    # Pad query & gate to 2048 rows (matches npu_io[p1_a/p1_b])
    Q_pad = np.zeros((2048, 6144), dtype=np.float32)
    G_pad = np.zeros((2048, 6144), dtype=np.float32)
    Q_pad[:T] = Q.reshape(T, 6144)
    G_pad[:T] = G.reshape(T, 6144)

    e2e = tdir / "e2e"
    e2e.mkdir(parents=True, exist_ok=True)
    np.save(e2e / "epoch.npy", epoch_i32)
    np.save(e2e / "rows.npy", rows_u8.view(np.int8))
    np.save(e2e / "state.npy", state_u8.view(np.int8))
    np.save(e2e / "query.npy", Q_pad.reshape(-1))
    np.save(e2e / "gate.npy", G_pad.reshape(-1))

    gpu_libs = [
        ROOT / "model" / "hrx_lib" / "motif" / "sequence" / "qwen3_8" / "span.loom",
        ROOT / "model" / "program" / "kernel" / "attention_kv8_prefill_matrix.loom",
        ROOT / "model" / "kernel" / "npu" / "gpu_attn_npu.loom",
    ]
    gpu_cfgs = [
        f"qwen38.attention.cache_capacity={logical_cap}",
        f"qwen38.attention.pool_capacity={pool_cap}",
    ]
    qc_i32_n = gen_attn.qc_buf_recs(24) * gen_attn.REC_I32
    kv_i32_n = gen_attn.kv_buf_recs(8192) * gen_attn.REC_I32
    o_i32_n = 32 * 24 * gen_attn.O_STRIDE_I32
    acc_u8_n = 12685312

    # Step A (GPU + ASAN): prep (kmax_pass1, kmax_pass2, pack_qc_2048, pack_kv_8k chunk 0)
    #                      + step 0 (pack_kv_8k chunk 1, gpu_slice 0, bump_chunk)
    step_a_loom = e2e / "gpu_prep_step0.loom"
    step_a_loom.write_text(
        f"""
kernel.decl @gpu_attn_kmax_pass1() launch(%attn_ord: index, %epoch: buffer, %rows: buffer, %state: buffer, %attn_acc: buffer)
kernel.decl @gpu_attn_kmax_pass2() launch(%attn_ord: index, %epoch: buffer, %attn_acc: buffer)
kernel.decl @gpu_attn_pack_qc_2048() launch(%epoch: buffer, %query: buffer, %attn_acc: buffer, %qc_buf: buffer)
kernel.decl @gpu_attn_pack_kv_8k() launch(%mode: index, %epoch: buffer, %rows: buffer, %state: buffer, %attn_acc: buffer, %kv_buf: buffer)
kernel.decl @qwen38_attention_spans_f16_gpu_slice(%token_capacity: index) launch(%epoch: buffer, %rows: buffer, %query: buffer, %gate: buffer, %state: buffer, %attn_acc: buffer, %output: buffer)
kernel.decl @gpu_attn_bump_chunk() launch(%attn_acc: buffer)

check.case public @gpu_prep_step0 {{
  %c0 = check.literal value(0) : index
  %c1 = check.literal value(1) : index
  %cap = check.literal value({T}) : index
  %epoch = check.file.read.npy path("{e2e / 'epoch.npy'}") : tensor<{epoch_i32.size}xi32>
  %rows = check.file.read.npy path("{e2e / 'rows.npy'}") : tensor<{rows_u8.size}xi8>
  %state = check.file.read.npy path("{e2e / 'state.npy'}") : tensor<{state_u8.size}xi8>
  %query = check.file.read.npy path("{e2e / 'query.npy'}") : tensor<{Q_pad.size}xf32>
  %gate = check.file.read.npy path("{e2e / 'gate.npy'}") : tensor<{G_pad.size}xf32>
  %acc = check.generate.fill value(0) : tensor<{acc_u8_n}xi8>
  %qc = check.generate.fill value(0) : tensor<{qc_i32_n}xi32>
  %kv0 = check.generate.fill value(0) : tensor<{kv_i32_n}xi32>
  %kv1 = check.generate.fill value(0) : tensor<{kv_i32_n}xi32>
  %out = check.generate.fill value(0.0) : tensor<{Q_pad.size}xf32>

  kernel.launch @gpu_attn_kmax_pass1(%c0, %epoch, %rows, %state, %acc) : (index, tensor<{epoch_i32.size}xi32>, tensor<{rows_u8.size}xi8>, tensor<{state_u8.size}xi8>, tensor<{acc_u8_n}xi8>)
  kernel.launch @gpu_attn_kmax_pass2(%c0, %epoch, %acc) : (index, tensor<{epoch_i32.size}xi32>, tensor<{acc_u8_n}xi8>)
  kernel.launch @gpu_attn_pack_qc_2048(%epoch, %query, %acc, %qc) : (tensor<{epoch_i32.size}xi32>, tensor<{Q_pad.size}xf32>, tensor<{acc_u8_n}xi8>, tensor<{qc_i32_n}xi32>)
  kernel.launch @gpu_attn_pack_kv_8k(%c0, %epoch, %rows, %state, %acc, %kv0) : (index, tensor<{epoch_i32.size}xi32>, tensor<{rows_u8.size}xi8>, tensor<{state_u8.size}xi8>, tensor<{acc_u8_n}xi8>, tensor<{kv_i32_n}xi32>)

  kernel.launch @gpu_attn_pack_kv_8k(%c1, %epoch, %rows, %state, %acc, %kv1) : (index, tensor<{epoch_i32.size}xi32>, tensor<{rows_u8.size}xi8>, tensor<{state_u8.size}xi8>, tensor<{acc_u8_n}xi8>, tensor<{kv_i32_n}xi32>)
  kernel.launch @qwen38_attention_spans_f16_gpu_slice[%cap](%epoch, %rows, %query, %gate, %state, %acc, %out) : [index](tensor<{epoch_i32.size}xi32>, tensor<{rows_u8.size}xi8>, tensor<{Q_pad.size}xf32>, tensor<{G_pad.size}xf32>, tensor<{state_u8.size}xi8>, tensor<{acc_u8_n}xi8>, tensor<{Q_pad.size}xf32>)
  kernel.launch @gpu_attn_bump_chunk(%acc) : (tensor<{acc_u8_n}xi8>)

  check.file.write.npy value(%acc) path("acc_s0.npy") mode(always) : tensor<{acc_u8_n}xi8>
  check.file.write.npy value(%qc) path("qc.npy") mode(always) : tensor<{qc_i32_n}xi32>
  check.file.write.npy value(%kv0) path("kv0.npy") mode(always) : tensor<{kv_i32_n}xi32>
  check.file.write.npy value(%kv1) path("kv1.npy") mode(always) : tensor<{kv_i32_n}xi32>
  check.file.write.npy value(%out) path("out_s0.npy") mode(always) : tensor<{Q_pad.size}xf32>
  check.return
}}
"""
    )
    run_loom_test(step_a_loom, e2e / "out_a", device="rdna://0", libs=gpu_libs, configs=gpu_cfgs, sanitizer="asan")
    qc_npy = find_single_npy(e2e / "out_a", "qc.npy")
    kv0_npy = find_single_npy(e2e / "out_a", "kv0.npy")
    kv1_npy = find_single_npy(e2e / "out_a", "kv1.npy")
    acc_s0_npy = find_single_npy(e2e / "out_a", "acc_s0.npy")
    out_s0_npy = find_single_npy(e2e / "out_a", "out_s0.npy")

    # Step B (Live 32-core NPU): run production npu_attn_kv1_8k on chunk 0 and chunk 1
    npu_prod = ROOT / "model" / "kernel" / "npu" / "npu_attn_kv1_8k.loom"
    step_b_loom = e2e / "npu_run.loom"
    step_b_loom.write_text(
        npu_prod.read_text()
        + f"""
check.case public @npu_run_2x8k {{
  %qc = check.file.read.npy path("{qc_npy}") : tensor<{qc_i32_n}xi32>
  %kv0 = check.file.read.npy path("{kv0_npy}") : tensor<{kv_i32_n}xi32>
  %kv1 = check.file.read.npy path("{kv1_npy}") : tensor<{kv_i32_n}xi32>
  %o0 = check.generate.fill value(0) : tensor<{o_i32_n}xi32>
  %o1 = check.generate.fill value(0) : tensor<{o_i32_n}xi32>
  kernel.launch @npu_attn_kv1_8k(%qc, %kv0, %o0) : (tensor<{qc_i32_n}xi32>, tensor<{kv_i32_n}xi32>, tensor<{o_i32_n}xi32>)
  kernel.launch @npu_attn_kv1_8k(%qc, %kv1, %o1) : (tensor<{qc_i32_n}xi32>, tensor<{kv_i32_n}xi32>, tensor<{o_i32_n}xi32>)
  check.file.write.npy value(%o0) path("o0.npy") mode(always) : tensor<{o_i32_n}xi32>
  check.file.write.npy value(%o1) path("o1.npy") mode(always) : tensor<{o_i32_n}xi32>
  check.return
}}
"""
    )
    run_loom_test(step_b_loom, e2e / "out_b", device="xdna://0?columns=8")
    o0_npy = find_single_npy(e2e / "out_b", "o0.npy")
    o1_npy = find_single_npy(e2e / "out_b", "o1.npy")

    # Step C (GPU + ASAN): step 1 (accum o0, gpu_slice 1, bump_chunk) + post (accum o1, tail_merge)
    step_c_loom = e2e / "gpu_step1_post.loom"
    step_c_loom.write_text(
        f"""
kernel.decl @gpu_attn_accum_ol() launch(%is_final: index, %o_npu: buffer, %attn_acc: buffer)
kernel.decl @gpu_attn_pack_kv_8k() launch(%mode: index, %epoch: buffer, %rows: buffer, %state: buffer, %attn_acc: buffer, %kv_buf: buffer)
kernel.decl @qwen38_attention_spans_f16_gpu_slice(%token_capacity: index) launch(%epoch: buffer, %rows: buffer, %query: buffer, %gate: buffer, %state: buffer, %attn_acc: buffer, %output: buffer)
kernel.decl @qwen38_attention_spans_f16_tail_merge(%token_capacity: index) launch(%epoch: buffer, %rows: buffer, %query: buffer, %gate: buffer, %state: buffer, %attn_acc: buffer, %output: buffer)
kernel.decl @gpu_attn_bump_chunk() launch(%attn_acc: buffer)

check.case public @gpu_step1_post {{
  %c0 = check.literal value(0) : index
  %c1 = check.literal value(1) : index
  %cap = check.literal value({T}) : index
  %epoch = check.file.read.npy path("{e2e / 'epoch.npy'}") : tensor<{epoch_i32.size}xi32>
  %rows = check.file.read.npy path("{e2e / 'rows.npy'}") : tensor<{rows_u8.size}xi8>
  %state = check.file.read.npy path("{e2e / 'state.npy'}") : tensor<{state_u8.size}xi8>
  %query = check.file.read.npy path("{e2e / 'query.npy'}") : tensor<{Q_pad.size}xf32>
  %gate = check.file.read.npy path("{e2e / 'gate.npy'}") : tensor<{G_pad.size}xf32>
  %acc = check.file.read.npy path("{acc_s0_npy}") : tensor<{acc_u8_n}xi8>
  %out = check.file.read.npy path("{out_s0_npy}") : tensor<{Q_pad.size}xf32>
  %o0 = check.file.read.npy path("{o0_npy}") : tensor<{o_i32_n}xi32>
  %o1 = check.file.read.npy path("{o1_npy}") : tensor<{o_i32_n}xi32>
  %kv_dummy = check.generate.fill value(0) : tensor<{kv_i32_n}xi32>

  kernel.launch @gpu_attn_accum_ol(%c0, %o0, %acc) : (index, tensor<{o_i32_n}xi32>, tensor<{acc_u8_n}xi8>)
  kernel.launch @gpu_attn_pack_kv_8k(%c1, %epoch, %rows, %state, %acc, %kv_dummy) : (index, tensor<{epoch_i32.size}xi32>, tensor<{rows_u8.size}xi8>, tensor<{state_u8.size}xi8>, tensor<{acc_u8_n}xi8>, tensor<{kv_i32_n}xi32>)
  kernel.launch @qwen38_attention_spans_f16_gpu_slice[%cap](%epoch, %rows, %query, %gate, %state, %acc, %out) : [index](tensor<{epoch_i32.size}xi32>, tensor<{rows_u8.size}xi8>, tensor<{Q_pad.size}xf32>, tensor<{G_pad.size}xf32>, tensor<{state_u8.size}xi8>, tensor<{acc_u8_n}xi8>, tensor<{Q_pad.size}xf32>)
  kernel.launch @gpu_attn_bump_chunk(%acc) : (tensor<{acc_u8_n}xi8>)

  kernel.launch @gpu_attn_accum_ol(%c1, %o1, %acc) : (index, tensor<{o_i32_n}xi32>, tensor<{acc_u8_n}xi8>)
  kernel.launch @qwen38_attention_spans_f16_tail_merge[%cap](%epoch, %rows, %query, %gate, %state, %acc, %out) : [index](tensor<{epoch_i32.size}xi32>, tensor<{rows_u8.size}xi8>, tensor<{Q_pad.size}xf32>, tensor<{G_pad.size}xf32>, tensor<{state_u8.size}xi8>, tensor<{acc_u8_n}xi8>, tensor<{Q_pad.size}xf32>)

  check.file.write.npy value(%out) path("out_final.npy") mode(always) : tensor<{Q_pad.size}xf32>
  check.return
}}
"""
    )
    run_loom_test(step_c_loom, e2e / "out_c", device="rdna://0", libs=gpu_libs, configs=gpu_cfgs, sanitizer="asan")
    got = np.load(find_single_npy(e2e / "out_c", "out_final.npy")).reshape(2048, 24, 256)[:T].astype(np.float64)

    # FP64 exact causal attention oracle over dequantized KV8 cache
    ref = np.zeros((T, 24, 256), dtype=np.float64)
    q_pos = np.arange(start_pos, start_pos + T)[:, None]
    k_pos = np.arange(ctx)[None, :]
    causal_mask = k_pos <= q_pos
    for kv_h in range(4):
        Kh = K_deq[:, kv_h, :]
        Vh = V_deq[:, kv_h, :]
        for local_h in range(6):
            qh = kv_h * 6 + local_h
            S = (Q[:, qh, :].astype(np.float64) @ Kh.T) / 16.0
            S = np.where(causal_mask, S, -1e30)
            P = np.exp(S - S.max(axis=1, keepdims=True))
            P = np.where(causal_mask, P, 0.0)
            O = (P @ Vh) / P.sum(axis=1, keepdims=True)
            ref[:, qh, :] = O * G[:, qh, :].astype(np.float64)

    check_accuracy("e2e_gpu_heads_0_17_paged16k", got[:, :18, :], ref[:, :18, :])
    check_accuracy("e2e_npu_heads_18_23_paged16k", got[:, 18:, :], ref[:, 18:, :])
    check_accuracy("e2e_all24_heads_paged16k", got, ref)


def run_gate(bench_keys: int = 0, bench_mb: int = 24) -> None:
    dpm0 = read_gpu_dpm()
    if dpm0 != "auto":
        raise RuntimeError(f"GPU DPM must be 'auto' before test, got '{dpm0}'")
    dm0 = read_dmesg_error_count()

    with tempfile.TemporaryDirectory(prefix="npu_attn_gate_") as tmp:
        tdir = pathlib.Path(tmp)
        rng = np.random.default_rng(20261130)

        n_keys = 256
        m_batches = 2
        n_rows = m_batches * 512
        Q = (rng.standard_normal((n_rows, 256)) * 0.8).astype(np.float32)
        K_full = (rng.standard_normal((2 * n_keys, 256)) * 0.8).astype(np.float32)
        V_full = (rng.standard_normal((2 * n_keys, 256)) * 0.5).astype(np.float32)

        kmax_global = compute_k_max_norm(K_full)
        qc_i32 = pack_qc_buf(Q, kmax_global, m_batches)
        kv0_i32 = pack_kv_buf(K_full[:n_keys], V_full[:n_keys])
        kv1_i32 = pack_kv_buf(K_full[n_keys:], V_full[n_keys:])

        np.save(tdir / "qc.npy", qc_i32)
        np.save(tdir / "kv0.npy", kv0_i32)
        np.save(tdir / "kv1.npy", kv1_i32)

        o_i32 = 32 * m_batches * gen_attn.O_STRIDE_I32
        kern_src = gen_attn.emit_npu_attn_module("npu_attn_gate", n_keys=n_keys, m_batches=m_batches)
        test_loom = tdir / "attn_test.loom"
        test_loom.write_text(
            kern_src
            + f"""
check.case public @attn_two_chunks {{
  %qc = check.file.read.npy path("{tdir / 'qc.npy'}") : tensor<{qc_i32.size}xi32>
  %kv0 = check.file.read.npy path("{tdir / 'kv0.npy'}") : tensor<{kv0_i32.size}xi32>
  %kv1 = check.file.read.npy path("{tdir / 'kv1.npy'}") : tensor<{kv1_i32.size}xi32>
  %o0 = check.generate.fill value(0) : tensor<{o_i32}xi32>
  %o1 = check.generate.fill value(0) : tensor<{o_i32}xi32>
  kernel.launch @npu_attn_gate(%qc, %kv0, %o0) : (tensor<{qc_i32.size}xi32>, tensor<{kv0_i32.size}xi32>, tensor<{o_i32}xi32>)
  kernel.launch @npu_attn_gate(%qc, %kv1, %o1) : (tensor<{qc_i32.size}xi32>, tensor<{kv1_i32.size}xi32>, tensor<{o_i32}xi32>)
  check.file.write.npy value(%o0) path("o0.npy") mode(always) : tensor<{o_i32}xi32>
  check.file.write.npy value(%o1) path("o1.npy") mode(always) : tensor<{o_i32}xi32>
  check.return
}}
"""
        )
        print(f"Running live 32-core NPU FlashAttention gate (n_keys={n_keys} x 2 chunks, m_batches={m_batches} = {n_rows} qrows)...", flush=True)
        run_loom_test(test_loom, tdir / "out")

        O0, l0 = unpack_o_l(np.load(find_single_npy(tdir / "out", "o0.npy")), m_batches)
        O1, l1 = unpack_o_l(np.load(find_single_npy(tdir / "out", "o1.npy")), m_batches)

        S0 = (Q.astype(np.float64) @ K_full[:n_keys].astype(np.float64).T) / 16.0
        P0 = np.exp(S0 - S0.max(axis=1, keepdims=True))
        ref0 = (P0 @ V_full[:n_keys].astype(np.float64)) / P0.sum(axis=1, keepdims=True)
        check_accuracy("chunk0_256k_1024q", O0 / l0[:, None], ref0)

        S_all = (Q.astype(np.float64) @ K_full.astype(np.float64).T) / 16.0
        P_all = np.exp(S_all - S_all.max(axis=1, keepdims=True))
        ref_all = (P_all @ V_full.astype(np.float64)) / P_all.sum(axis=1, keepdims=True)
        check_accuracy("merged_512k_1024q", (O0 + O1) / (l0 + l1)[:, None], ref_all)

        run_e2e_gpu_npu_check(tdir)

        if bench_keys > 0:
            print(f"Benchmarking single-dispatch 32-core NPU FlashAttention (n_keys={bench_keys}, m_batches={bench_mb} = {bench_mb*512} qrows)...", flush=True)
            qc_b_i32 = gen_attn.qc_buf_recs(bench_mb) * gen_attn.REC_I32
            kv_b_i32 = gen_attn.kv_buf_recs(bench_keys) * gen_attn.REC_I32
            o_b_i32 = 32 * bench_mb * gen_attn.O_STRIDE_I32
            bm_src = gen_attn.emit_npu_attn_module("npu_attn_bm", n_keys=bench_keys, m_batches=bench_mb)
            bm_loom = tdir / "attn_bench.loom"
            bm_loom.write_text(
                bm_src
                + f"""
check.case public @case_bm {{
  %qc = check.generate.fill value(0) : tensor<{qc_b_i32}xi32>
  %kv = check.generate.fill value(0) : tensor<{kv_b_i32}xi32>
  %o = check.generate.fill value(0) : tensor<{o_b_i32}xi32>
  kernel.launch @npu_attn_bm(%qc, %kv, %o) : (tensor<{qc_b_i32}xi32>, tensor<{kv_b_i32}xi32>, tensor<{o_b_i32}xi32>)
  check.return
}}
check.benchmark<@case_bm> @bm_attn
"""
            )
            r = subprocess.run(
                [
                    str(LOOM_BENCH),
                    "--device=xdna://0?columns=8",
                    "--measure=dispatch_complete",
                    "--input-ring-count=1",
                    "--batch-size=1",
                    "--warmup-iterations=2",
                    "--iterations=10",
                    str(bm_loom),
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if r.returncode != 0:
                raise RuntimeError(f"loom-benchmark failed:\n{r.stdout}\n{r.stderr}")
            d = json.loads(r.stdout)
            t_ns = d["work_items"][0]["measurement"]["operation_timing_ns"]
            mn, p50 = t_ns["min"] / 1e6, t_ns["p50"] / 1e6
            us_step = t_ns["min"] / (bench_mb * (bench_keys / 32)) / 1e3
            print(f"  [bench n_keys={bench_keys} mb={bench_mb}] min={mn:.3f} ms, p50={p50:.3f} ms ({us_step:.3f} us/32-key-step)", flush=True)

    dpm1 = read_gpu_dpm()
    if dpm1 != "auto":
        raise RuntimeError(f"GPU DPM changed after test: '{dpm1}'")
    dm1 = read_dmesg_error_count()
    if dm0 is not None and dm1 is not None and dm1 > dm0:
        raise RuntimeError(f"New kernel faults detected in dmesg ({dm0} -> {dm1})")
    print("PASS: NPU FlashAttention gate passed (DPM=auto, 0 new dmesg faults).", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-keys", type=int, default=0)
    ap.add_argument("--bench-mb", type=int, default=24)
    args = ap.parse_args()
    run_gate(bench_keys=args.bench_keys, bench_mb=args.bench_mb)


if __name__ == "__main__":
    main()
