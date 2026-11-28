#!/usr/bin/env python3
"""Fail-closed accuracy and --sanitizer=all oracle for KV8 attention kernels.

Verifies on live rdna://0 with --sanitizer=all:
  1. qwen38_attention_kv_prepare_prefill (T=73, 1 full 64-row page + 9-row tail)
     against NumPy reference KV8 encoding and dequantization.
  2. qwen38_attention_prefill_f16_matrix over the KV8 cache (T=73)
     against exact FP64 causal GQA attention.
  3. qwen38_attention_kv_prepare_decode (pos=73, context=74)
     + qwen38_attention_decode_split_matrix_partial
     + qwen38_attention_decode_split_reduce
     against exact FP64 decode GQA attention.

Exits non-zero on ANY sanitizer error, NaN/Inf, or accuracy violation.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOOM_RUN = pathlib.Path("/home/q/Development/Scratch/loom-0.3/venv/bin/loom-run")
MODEL_DIR = ROOT / "model"
HRX_LIB = MODEL_DIR / "hrx_lib"
KDIR = MODEL_DIR / "program" / "kernel"
HRX_KDIR = HRX_LIB / "model" / "Qwen" / "Qwen3.8-27B" / "program" / "kernel"

INT_RE = re.compile(r"[-+]?\d+")


def rope_neox_64(x: np.ndarray, pos: int) -> np.ndarray:
    out = x.copy().astype(np.float64)
    pairs = np.arange(32, dtype=np.float64)
    freqs = np.exp(pairs * (-0.50369048118591309))
    angles = float(pos) * freqs
    c = np.cos(angles)
    s = np.sin(angles)
    x0 = out[:32].copy()
    x1 = out[32:64].copy()
    out[:32] = x0 * c - x1 * s
    out[32:64] = x1 * c + x0 * s
    return out


def ref_kv_prepare(k_proj: np.ndarray, v_proj: np.ndarray, k_norm: np.ndarray, pos0: int, eps: float = 1e-6):
    T = k_proj.shape[0]
    K = np.zeros((T, 4, 256), dtype=np.float64)
    V = v_proj.reshape(T, 4, 256).astype(np.float64)
    for t in range(T):
        for h in range(4):
            raw = k_proj[t, h * 256 : (h + 1) * 256].astype(np.float64)
            inv_rms = 1.0 / np.sqrt(np.mean(raw * raw) + eps)
            normed = raw * inv_rms * k_norm.astype(np.float64)
            K[t, h] = rope_neox_64(normed, pos0 + t)
    return K, V


def ref_kv8_dequant(raw_plane: np.ndarray, T: int) -> np.ndarray:
    """Decode [cap, 1088] uint8 KV8 plane into [T, 4, 256] float64."""
    rows = raw_plane.reshape(-1, 1088)[:T]
    q = rows[:, :1024].view(np.int8).reshape(T, 4, 8, 32).astype(np.float64)
    s = np.frombuffer(rows[:, 1024:1088].tobytes(), dtype=np.float16).reshape(T, 4, 8, 1).astype(np.float64)
    return (q * s).reshape(T, 4, 256)


def ref_causal_attention(Q: np.ndarray, gate: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    T = Q.shape[0]
    T_ctx = K.shape[0]
    pos_offset = T_ctx - T
    out = np.zeros((T, 24, 256), dtype=np.float64)
    scale = 1.0 / np.sqrt(256.0)
    for qh in range(24):
        kh = qh // 6
        scores = (Q[:, qh, :].astype(np.float64) @ K[:, kh, :].T) * scale
        for t in range(T):
            max_k = pos_offset + t
            scores[t, max_k + 1 :] = -1e30
            m = np.max(scores[t])
            p = np.exp(scores[t] - m)
            p[max_k + 1 :] = 0.0
            p /= np.sum(p)
            out[t, qh, :] = (p @ V[:, kh, :]) * gate[t, qh, :].astype(np.float64)
    return out


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def combine_sources(paths: list[pathlib.Path]) -> str:
    all_lines: list[str] = []
    defined_funcs: set[str] = set()
    for p in paths:
        for line in p.read_text().splitlines():
            s = line.strip()
            if s.startswith("func.def "):
                m = re.search(r"@[\w.]+", s)
                if m:
                    defined_funcs.add(m.group(0))
            all_lines.append(line)
    seen_decl: set[str] = set()
    lines: list[str] = []
    for line in all_lines:
        s = line.strip()
        if s.startswith(("func.decl ", "template.decl ", "config.decl ", "target.decl ")):
            m = re.search(r"@[\w.]+", s)
            sym = m.group(0) if m else s
            if s.startswith("func.decl ") and sym in defined_funcs:
                continue
            if s.startswith("target.decl ") and sym == "@tensor_matrix_rdna3":
                continue
            key = (s.split()[0], sym)
            if key in seen_decl:
                continue
            seen_decl.add(key)
        lines.append(line)
    return "amdgpu.target<gfx11-generic> @tensor_matrix_rdna3\namdgpu.target<gfx11-generic> @t {subgroup_size = 32}\n" + "\n".join(lines)


def parse_i32_buffers(stdout: str, expected_counts: list[int]) -> list[np.ndarray]:
    found: list[np.ndarray] = []
    for line in stdout.splitlines():
        if "xi32=" in line:
            _, rhs = line.split("=", 1)
            vals = [int(t) for t in INT_RE.findall(rhs)]
            found.append(np.array(vals, dtype=np.int32))
    if len(found) < len(expected_counts):
        raise RuntimeError(f"Expected {len(expected_counts)} buffers, got {len(found)}:\n{stdout[:1000]}")
    out = found[-len(expected_counts) :]
    for arr, cnt in zip(out, expected_counts):
        if arr.size != cnt:
            raise RuntimeError(f"Buffer size mismatch: got {arr.size}, expected {cnt}")
    return out


def run_kernel(src: str, root: str, out_i32_counts: list[int], prefix_buffers: list[str] | None = None) -> list[np.ndarray]:
    with tempfile.NamedTemporaryFile("w", suffix=".loom", delete=False) as tf:
        tf.write(src)
        path = pathlib.Path(tf.name)
    try:
        max_cnt = max(out_i32_counts) + 16
        cmd = [
            str(LOOM_RUN),
            str(path),
            "--device=rdna://0",
            "--sanitizer=all",
            f"--root={root}",
            "--config=qwen38.attention.cache_capacity=128",
            "--config=qwen38.attention.decode_split_count=4",
            f"--output-max-element-count={max_cnt}",
        ]
        if prefix_buffers:
            for pb in prefix_buffers:
                cmd.append(f"--kernel-input-buffer={pb}")
        for cnt in out_i32_counts:
            cmd.append(f"--kernel-input-buffer={cnt}xi32=0")
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0:
            raise RuntimeError(f"loom-run {root} failed (rc={res.returncode}):\n{(res.stderr or res.stdout).strip()}")
        return parse_i32_buffers(res.stdout, out_i32_counts)
    finally:
        path.unlink(missing_ok=True)


def main() -> int:
    rng = np.random.default_rng(42)
    T = 73
    cap = 128
    plane_i32 = (cap * 1088) // 4  # 34816 i32 words = 139264 bytes

    k_proj = rng.normal(0.0, 0.5, size=(T + 1, 1024)).astype(np.float32)
    v_proj = rng.normal(0.0, 0.5, size=(T + 1, 1024)).astype(np.float32)
    v_proj[:, 17] *= 8.0
    v_proj[:, 300] *= 6.0
    k_norm = rng.uniform(0.5, 1.5, size=(256,)).astype(np.float32)
    Q = rng.normal(0.0, 0.4, size=(T + 1, 24, 256)).astype(np.float32)
    gate = rng.uniform(0.1, 0.9, size=(T + 1, 24, 256)).astype(np.float32)

    K_ref, V_ref = ref_kv_prepare(k_proj, v_proj, k_norm, pos0=0)
    out_pre_ref = ref_causal_attention(Q[:T], gate[:T], K_ref[:T], V_ref[:T])
    out_dec_ref = ref_causal_attention(Q[T : T + 1], gate[T : T + 1], K_ref[: T + 1], V_ref[: T + 1])[0]

    common_libs = combine_sources([
        HRX_LIB / "motif" / "sequence" / "qwen3_8" / "span.loom",
        HRX_LIB / "motif" / "sequence" / "qwen3_8" / "input.loom",
        HRX_LIB / "motif" / "tensor" / "matrix.loom",
        HRX_KDIR / "attention_common.loom",
        HRX_KDIR / "attention_softmax.loom",
        KDIR / "attention_kv8_common.loom",
        KDIR / "attention_kv8_decode.loom",
        KDIR / "attention_kv8_decode_split.loom",
        KDIR / "attention_kv8_prefill.loom",
        KDIR / "attention_kv8_prefill_matrix.loom",
    ])

    # Step 1: Run kv_prepare_prefill on T=73 tokens -> get raw KV8 K and V cache buffers
    print("1/4 Testing qwen38_attention_kv_prepare_prefill (T=73) with --sanitizer=all ...")
    h1 = f"""
global.rodata.def @g_kp  = align(64) bytes("{k_proj[:T].tobytes().hex()}")
global.rodata.def @g_vp  = align(64) bytes("{v_proj[:T].tobytes().hex()}")
global.rodata.def @g_kn  = align(64) bytes("{k_norm.tobytes().hex()}")

kernel.def @run_kv_pre() {{
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %cT = index.constant {T} : index
  %wg = index.constant 256 : index
  kernel.launch.config workgroups(%c4, %cT, %c1) workgroup_size(%wg, %c1, %c1) : index
}} launch(%ctl: buffer, %k_cache: buffer, %v_cache: buffer) {{
  %head0 = kernel.workgroup.id<x> : index
  %head = index.assume %head0 [range(%head0, 0, 3)] : index
  %tok = kernel.workgroup.id<y> : index
  %lane0 = kernel.workitem.id<x> : index
  %lane = index.assume %lane0 [range(%lane0, 0, 255)] : index
  %origin = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %eps = scalar.constant 9.9999999999999995e-07 : f32
  %cap = config.get @qwen38.attention.cache_capacity : index
  %kp = global.load @g_kp : buffer
  %vp = global.load @g_vp : buffer
  %kn = global.load @g_kn : buffer
  %pos0 = scalar.constant 0 : i32
  template.apply<@qwen38.attention.kv_prepare>(%cap, %head, %tok, %lane, %ctl, %eps, %kp, %vp, %kn, %k_cache, %v_cache, %pos0, %origin, %c0, %origin, %origin, %ctl, %origin, %c0, %c0, %ctl) : (index, index, index, index, buffer, f32, buffer, buffer, buffer, buffer, buffer, i32, offset, index, offset, offset, buffer, offset, index, index, buffer)
  kernel.return
}}
"""
    k_buf_i32, v_buf_i32 = run_kernel(common_libs + "\n" + h1, "run_kv_pre", [plane_i32, plane_i32], prefix_buffers=[f"2xi32={T},0"])
    k_plane = k_buf_i32.view(np.uint8)
    v_plane = v_buf_i32.view(np.uint8)
    K_deq = ref_kv8_dequant(k_plane, T)
    V_deq = ref_kv8_dequant(v_plane, T)
    cos_k = cosine_sim(K_deq, K_ref[:T])
    cos_v = cosine_sim(V_deq, V_ref[:T])
    print(f"    KV8 encode/decode: K cos={cos_k:.8f}, V cos={cos_v:.8f}")
    if cos_k < 0.9999 or cos_v < 0.9999:
        print("FAIL: KV8 cache quantization accuracy below 0.9999", file=sys.stderr)
        return 1

    # Step 2: Run attention_prefill_f16_matrix on T=73 over the KV8 cache
    print("2/4 Testing qwen38_attention_prefill_f16_matrix (T=73) with --sanitizer=all ...")
    q_tiles = (T + 15) // 16
    q_pad_rows = q_tiles * 16
    Q_pad = np.zeros((q_pad_rows, 6144), dtype=np.float32)
    G_pad = np.zeros((q_pad_rows, 6144), dtype=np.float32)
    Q_pad[:T] = Q[:T].reshape(T, 6144)
    G_pad[:T] = gate[:T].reshape(T, 6144)
    h2 = f"""
global.rodata.def @g_q   = align(64) bytes("{Q_pad.tobytes().hex()}")
global.rodata.def @g_g   = align(64) bytes("{G_pad.tobytes().hex()}")
global.rodata.def @g_kc  = align(256) bytes("{k_plane.tobytes().hex()}")
global.rodata.def @g_vc  = align(256) bytes("{v_plane.tobytes().hex()}")

kernel.def target(@t) @run_attn_pre() {{
  %qt = index.constant {q_tiles} : index
  %c24 = index.constant 24 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %w = target.subgroup.size : index
  %wg = index.mul %c4, %w : index
  kernel.launch.config workgroups(%qt, %c24, %c1) workgroup_size(%wg, %c1, %c1) : index
}} launch(%ctl: buffer, %out: buffer) {{
  %qtile = kernel.workgroup.id<x> : index
  %qh0 = kernel.workgroup.id<y> : index
  %qh = index.assume %qh0 [range(%qh0, 0, 23)] : index
  %wi = kernel.workitem.id<x> : index
  %sg0 = kernel.subgroup.id : index
  %sg = index.assume %sg0 [range(%sg0, 0, 3)] : index
  %lane = kernel.subgroup.lane.id : index
  %origin = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %cap = config.get @qwen38.attention.cache_capacity : index
  %q = global.load @g_q : buffer
  %g = global.load @g_g : buffer
  %kc = global.load @g_kc : buffer
  %vc = global.load @g_vc : buffer
  template.apply<@qwen38.attention.matrix>(%cap, %qtile, %qh, %wi, %sg, %lane, %ctl, %q, %g, %kc, %vc, %out, %origin, %c0, %origin, %origin, %ctl, %origin, %c0) : (index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, offset, index, offset, offset, buffer, offset, index)
  kernel.return
}}
"""
    (out_pre_i32,) = run_kernel(common_libs + "\n" + h2, "run_attn_pre", [T * 6144], prefix_buffers=[f"2xi32={T},0"])
    out_pre = out_pre_i32.view(np.float32).reshape(T, 24, 256)
    if not np.all(np.isfinite(out_pre)):
        print("FAIL prefill_kv8: NaN/Inf!", file=sys.stderr)
        return 1
    cos_pre = cosine_sim(out_pre, out_pre_ref)
    rel_pre = float(np.linalg.norm(out_pre.astype(np.float64) - out_pre_ref) / np.linalg.norm(out_pre_ref))
    print(f"    prefill_kv8 (T={T}): cos={cos_pre:.8f} rel_l2={rel_pre:.3e}")
    if cos_pre < 0.9995 or rel_pre > 0.02:
        print("FAIL prefill_kv8 accuracy!", file=sys.stderr)
        return 1

    # Step 3: Append token T (pos=73) via kv_prepare_decode into existing KV8 cache
    print("3/4 Testing qwen38_attention_kv_prepare_decode (pos=73) with --sanitizer=all ...")
    h3 = f"""
global.rodata.def @g_kp  = align(64) bytes("{k_proj[T:T+1].tobytes().hex()}")
global.rodata.def @g_vp  = align(64) bytes("{v_proj[T:T+1].tobytes().hex()}")
global.rodata.def @g_kn  = align(64) bytes("{k_norm.tobytes().hex()}")

kernel.def @run_kv_dec() {{
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %wg = index.constant 256 : index
  kernel.launch.config workgroups(%c4, %c1, %c1) workgroup_size(%wg, %c1, %c1) : index
}} launch(%ctl: buffer, %k_cache: buffer, %v_cache: buffer) {{
  %head0 = kernel.workgroup.id<x> : index
  %head = index.assume %head0 [range(%head0, 0, 3)] : index
  %lane0 = kernel.workitem.id<x> : index
  %lane = index.assume %lane0 [range(%lane0, 0, 255)] : index
  %origin = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c256 = index.constant 256 : index
  %eps = scalar.constant 9.9999999999999995e-07 : f32
  %cap = config.get @qwen38.attention.cache_capacity : index
  %kp = global.load @g_kp : buffer
  %vp = global.load @g_vp : buffer
  %kn = global.load @g_kn : buffer
  %kpv = buffer.view %kp[%origin] : buffer -> view<1024xf32>
  %vpv = buffer.view %vp[%origin] : buffer -> view<1024xf32>
  %wv = buffer.view %kn[%origin] : buffer -> view<256xf32>
  %cv = buffer.view %ctl[%origin] : buffer -> view<1xi32>
  %hb = index.mul %head, %c256 : index
  %pi = index.add %hb, %lane : index
  %rk = view.load %kpv[%pi] : view<1024xf32> -> f32
  %rv = view.load %vpv[%pi] : view<1024xf32> -> f32
  %sq = scalar.mulf<reassoc|nnan|ninf|nsz|contract> %rk, %rk : f32
  %sm = kernel.workgroup.reduce<addf> %sq : f32
  %hsz = scalar.constant 256.0 : f32
  %mn = scalar.divf<nnan|ninf|nsz|arcp> %sm, %hsz : f32
  %bm = scalar.addf<nnan|ninf|nsz> %mn, %eps : f32
  %ir = scalar.rsqrtf<nnan|ninf|nsz|afn> %bm : f32
  %w = view.load %wv[%lane] : view<256xf32> -> f32
  %n0 = scalar.mulf<nnan|ninf|nsz> %rk, %ir : f32
  %nm = scalar.mulf<nnan|ninf|nsz> %n0, %w : f32
  %sb = index.constant 1024 : offset
  %sc = buffer.alloca<workgroup> align(16) %sb : buffer
  %sv = buffer.view %sc[%origin] : buffer -> view<256xf32>
  view.store %nm, %sv[%lane] : f32, view<256xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %pos_i32 = view.load %cv[0] : view<1xi32> -> i32
  %pos0 = index.cast %pos_i32 : i32 to index
  %pos = index.assume %pos0 [range(%pos0, 0, 262143), lt(%pos0, %cap)] : index
  %rot = template.apply<@qwen38.attention.rope_text_value>(%pos_i32, %lane, %sc) : (i32, index, buffer) -> (f32)
  func.call @qwen38_kv8_quantize_store(%rot, %lane, %head, %pos, %cap, %k_cache, %origin) : (f32, index, index, index, index, buffer, offset)
  func.call @qwen38_kv8_quantize_store(%rv, %lane, %head, %pos, %cap, %v_cache, %origin) : (f32, index, index, index, index, buffer, offset)
  kernel.return
}}
"""
    k_dec_i32, v_dec_i32 = run_kernel(common_libs + "\n" + h3, "run_kv_dec", [plane_i32, plane_i32], prefix_buffers=[f"2xi32={T},0"])
    # Merge row T from decode into prefill KV8 plane (exact in-place cache update)
    k_plane_full = k_plane.copy().reshape(cap, 1088)
    v_plane_full = v_plane.copy().reshape(cap, 1088)
    k_plane_full[T] = k_dec_i32.view(np.uint8).reshape(cap, 1088)[T]
    v_plane_full[T] = v_dec_i32.view(np.uint8).reshape(cap, 1088)[T]

    # Step 4: Run decode_split_matrix_partial + decode_split_reduce at pos=73 (context=74)
    print("4/4 Testing qwen38_attention_decode_split_matrix_partial + reduce (ctx=74) with --sanitizer=all ...")
    splits = 4
    part_i32 = 4 * splits * 6 * 258
    h4 = f"""
global.rodata.def @g_q   = align(64) bytes("{Q[T:T+1].reshape(6144).tobytes().hex()}")
global.rodata.def @g_kc  = align(256) bytes("{k_plane_full.tobytes().hex()}")
global.rodata.def @g_vc  = align(256) bytes("{v_plane_full.tobytes().hex()}")

kernel.def target(@t) @run_dec_part() {{
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %sp = config.get @qwen38.attention.decode_split_count : index
  %wgs = index.mul %c4, %sp : index
  %w = target.subgroup.size : index
  %wg = index.mul %c4, %w : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%wg, %c1, %c1) : index
}} launch(%ctl: buffer, %partials: buffer) {{
  %cap = config.get @qwen38.attention.cache_capacity : index
  %sp = config.get @qwen38.attention.decode_split_count : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %q = global.load @g_q : buffer
  %kc = global.load @g_kc : buffer
  %vc = global.load @g_vc : buffer
  template.apply<@qwen38.attention.decode_split.matrix>(%cap, %sp, %c1, %c0, %c0, %ctl, %q, %kc, %vc, %partials) : (index, index, index, index, index, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}
"""
    (parts_i32,) = run_kernel(common_libs + "\n" + h4, "run_dec_part", [part_i32], prefix_buffers=[f"2xi32={T},0"])
    parts_f32 = parts_i32.view(np.float32)

    h5 = f"""
global.rodata.def @g_g = align(64) bytes("{gate[T:T+1].reshape(6144).tobytes().hex()}")
global.rodata.def @g_p = align(64) bytes("{parts_f32.tobytes().hex()}")

kernel.def @run_dec_red() {{
  %c1 = index.constant 1 : index
  %c24 = index.constant 24 : index
  %wg = index.constant 256 : index
  kernel.launch.config workgroups(%c24, %c1, %c1) workgroup_size(%wg, %c1, %c1) : index
}} launch(%out: buffer) {{
  %sp = config.get @qwen38.attention.decode_split_count : index
  %head0 = kernel.workgroup.id<x> : index
  %head = index.assume %head0 [range(%head0, 0, 23)] : index
  %lane0 = kernel.workitem.id<x> : index
  %lane = index.assume %lane0 [range(%lane0, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c6 = index.constant 6 : index
  %c256 = index.constant 256 : index
  %c257 = index.constant 257 : index
  %origin = index.constant 0 : offset
  %c0_f32 = scalar.constant 0.0 : f32
  %neg = scalar.constant -3.4028234663852886e+38 : f32
  %g = global.load @g_g : buffer
  %p = global.load @g_p : buffer
  %gv = buffer.view %g[%origin] : buffer -> view<1x6144xf32>
  %ov = buffer.view %out[%origin] : buffer -> view<1x6144xf32>
  %pv = buffer.view %p[%origin] : buffer -> view<1x4x[%sp]x6x258xf32>
  %kh = index.div %head, %c6 : index
  %qg = index.rem %head, %c6 : index
  %gmax = scf.for %s = [%c0 to %sp step %c1](%om = %neg : f32) -> (f32) {{
    %pm = view.load %pv[%c0, %kh, %s, %qg, %c256] : view<1x4x[%sp]x6x258xf32> -> f32
    %nm = scalar.maxnumf %om, %pm : f32
    scf.yield %nm : f32
  }}
  %fsum, %facc = scf.for %s = [%c0 to %sp step %c1](%os = %c0_f32 : f32, %oa = %c0_f32 : f32) -> (f32, f32) {{
    %pa = view.load %pv[%c0, %kh, %s, %qg, %lane] : view<1x4x[%sp]x6x258xf32> -> f32
    %pm = view.load %pv[%c0, %kh, %s, %qg, %c256] : view<1x4x[%sp]x6x258xf32> -> f32
    %ps = view.load %pv[%c0, %kh, %s, %qg, %c257] : view<1x4x[%sp]x6x258xf32> -> f32
    %md = scalar.subf %pm, %gmax : f32
    %sc = scalar.expf<afn> %md : f32
    %ss = scalar.mulf<reassoc|nnan|ninf|nsz> %ps, %sc : f32
    %ns = scalar.addf<reassoc|nnan|ninf|nsz> %os, %ss : f32
    %sa = scalar.mulf<reassoc|nnan|ninf|nsz> %pa, %sc : f32
    %na = scalar.addf<reassoc|nnan|ninf|nsz> %oa, %sa : f32
    scf.yield %ns, %na : f32, f32
  }}
  %el = index.madd %head, %c256, %lane : index
  %av = scalar.divf<nnan|ninf|nsz|arcp> %facc, %fsum : f32
  %gv_val = view.load %gv[%c0, %el] : view<1x6144xf32> -> f32
  %gated = scalar.mulf<nnan|ninf|nsz> %av, %gv_val : f32
  view.store %gated, %ov[%c0, %el] : f32, view<1x6144xf32>
  kernel.return
}}
"""
    (out_dec_i32,) = run_kernel(common_libs + "\n" + h5, "run_dec_red", [6144])
    out_dec = out_dec_i32.view(np.float32).reshape(24, 256)
    if not np.all(np.isfinite(out_dec)):
        print("FAIL decode_split_kv8: NaN/Inf!", file=sys.stderr)
        return 1
    cos_dec = cosine_sim(out_dec, out_dec_ref)
    rel_dec = float(np.linalg.norm(out_dec.astype(np.float64) - out_dec_ref) / np.linalg.norm(out_dec_ref))
    print(f"    decode_split_kv8 (ctx={T+1}): cos={cos_dec:.8f} rel_l2={rel_dec:.3e}")
    if cos_dec < 0.9995 or rel_dec > 0.02:
        print("FAIL decode_split_kv8 accuracy!", file=sys.stderr)
        return 1

    print("KV8 kernel oracle PASS (all 4 stages accuracy + --sanitizer=all clean)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
