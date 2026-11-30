#!/usr/bin/env python3
"""Generate single-dispatch 32-core AIE2P NPU FlashAttention Loom kernels (pure upstream Loom 0.3).

Architecture (32 cores = 16 N/S core pairs, single-dispatch m_batches=24, r_KV=1, zero LOOM_EXP_*):
  - Processes ALL 12,288 query rows (6 Q heads x 2048 tokens = 24 m_batches x 512 qrows)
    of 1 KV head over n_keys keys in ONE single XDNA dispatch (paying launch overhead ONCE!).
  - 2-channel ping-pong streaming per core (100% pure single-phase DMA, identical to gen_npu_ffn.py):
      S2MM #0 (kv_own_ch, 2-slot ring): interleaved K[j] (slot 0) and V[j] (slot 1), repeated
        m_batches times via periodic Shim DMA (index.rem %rec, %period). While core computes
        QK+softmax on K[j] (slot 0), DMA fills V[j] (slot 1); while core computes PV on V[j]
        (slot 1), DMA fills K[j+1] (slot 0)!
      S2MM #1 (qc_own_ch, 2-slot ring): sequential Q (16 recs) + C_pack (4 recs) = 20 recs
        per m_batch across all m_batches.
  - 4 Shim/MemTile 16-way hardware-multicast streams (cols 0..3):
      Shim/MT 0 -> 16 half=0 cores: KV_lo (interleaved K_lo[j], V_lo[j], periodic x m_batches)
      Shim/MT 1 -> 16 half=1 cores: KV_hi (interleaved K_hi[j], V_hi[j], periodic x m_batches)
      Shim/MT 2 -> 16 half=0 cores: QC_lo (m_batches x (16 Q_lo + 4 C_lo), sequential)
      Shim/MT 3 -> 16 half=1 cores: QC_hi (m_batches x (16 Q_hi + 4 C_hi), sequential)
  - One-pass Cauchy-Schwarz softmax (no max pass, no O rescale):
      Q is pre-scaled on GPU by log2(e) / 16.
      C_i = 232.0 - 0.5 - (||q_i||_2 * max_k ||k_k||_2 + 1.0) so U = Q K^T + C stays
      in [128, 232] (zero FP32 overflow up to 128K keys with ONES_FRAG = 1.0).
      Because all chunks share global C_i, chunk outputs (O, l) add linearly with zero rescale.
  - Buffer layouts (all 64-byte aligned, record = 4,608 B = 1,152 xi32):
      qc_buf (2 halves x m_batches x 20 recs x 4,608 B):
        half h in {0, 1}, batch mb in 0..m_batches-1:
          recs [0..15]:  Q for core id_in_h = col*2 + (r//2) in 0..15 (r in {h, h+2})
          recs [16..19]: C_pack[0..3] (4 cores x 512 B = 2,048 B + pad per rec)
      kv_buf (2 halves x (2 * n_k_steps) recs x 4,608 B):
        half h in {0, 1}, step j in 0..n_k_steps-1 (32 keys per step):
          rec 2*j:     K_h[j] (keys 32j+16h..+15, frag 2*d + kp, [8 keys][8 dims])
          rec 2*j + 1: V_h[j] (dims 128h..+127, 8 dim-strips x 4 kb x 2 dp, [8 dims][8 keys])
      o_buf (32 cores x m_batches x 17,408 B):
        core_id = col*4 + r, batch mb:
          [0..16383]:     O[16 dim-strips][4 blocks: c00,c01,c10,c11][8][8] F32
          [16384..16895]: l_acc[2 row-blocks][8][8] F32 (col 0 = row sum l_i)
          [16896..17407]: 512 B pad
"""
from __future__ import annotations

import argparse
import pathlib
import struct

REC_BYTES = 4608
REC_I32 = REC_BYTES // 4  # 1152
QC_RECS_PER_BATCH = 20  # 16 Q + 4 C_pack
O_STRIDE_BYTES = 17408  # 16 KB O + 1 KB l/pad
O_STRIDE_I32 = O_STRIDE_BYTES // 4  # 4352
PEER_CHUNK_BYTES = 1024
PEER_CHUNK_I32 = PEER_CHUNK_BYTES // 4  # 256
PEER_CHUNKS = O_STRIDE_BYTES // PEER_CHUNK_BYTES  # 17

EXP_B1 = 0.70312322192927
EXP_A2 = 0.23828125


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def qc_buf_recs(m_batches: int) -> int:
    return 2 * m_batches * QC_RECS_PER_BATCH


def kv_buf_recs(n_keys: int) -> int:
    return 2 * 2 * (n_keys // 32)


def _emit_exp2_4x_interleaved(e, svals: tuple[str, str, str, str], scratch: str) -> list[str]:
    """Emit 2x2-interleaved AIE2P core_exp2(U) across 4 8x8 F32 blocks."""
    M1, M2, M4 = "reg<aie2p.mbms>", "reg<aie2p.mbms x2>", "reg<aie2p.mbms x4>"
    X, Y = "reg<aie2p.vec256 x2>", "reg<aie2p.vec256 x4>"
    p_outs: list[str] = []
    for pair_idx in range(2):
        idxs = (2 * pair_idx, 2 * pair_idx + 1)
        for b in idxs:
            u = svals[b]
            for h in range(2):
                e(f"  %ex{b}_uh{h} = slice {u}[{2 * h}] : {M4} -> {M2}")
                e(f"  %ex{b}_tb{h} = vconv.bf16.fp32 %ex{b}_uh{h}")
        for b in idxs:
            for h in range(2):
                e(f"  %ex{b}_tl{h}, %ex{b}_tlm{h} = vmax_lt.s16x32 %ex{b}_tb{h}, %klo")
        for b in idxs:
            for h in range(2):
                e(f"  %ex{b}_tc{h}, %ex{b}_tcm{h} = vmin_ge.s16x32 %ex{b}_tl{h}, %khi")
        for b in idxs:
            for h in range(2):
                e(f"  %ex{b}_e16_{h} = vadd.16 %ex{b}_tc{h}, %ke")
                e(f"  vst.512.bf16x32 %ex{b}_e16_{h}, {scratch}, {(b % 2) * 128 + 64 * h}")
        for b in idxs:
            e(f"  %ex{b}_ym = concat(%ex{b}_tc0, %ex{b}_tc1) : ({X}, {X}) -> {Y}")
            e(f"  %ex{b}_y = mms.bf16.y-y {svals[b]}, %ex{b}_ym, %yo, %cf")
        for b in idxs:
            for h in range(2):
                e(f"  %ex{b}_ea{h} = vups.2x.x-to-c.unsigned %ex{b}_tc{h}, %sh7")
        for b in idxs:
            for h in range(2):
                e(f"  %ex{b}_e7_{h} = vsrs.2x.c-to-x.unsigned %ex{b}_ea{h}, %sh0")
        for b in idxs:
            for h in range(2):
                e(f"  %ex{b}_yh{h} = slice %ex{b}_y[{2 * h}] : {M4} -> {M2}")
                e(f"  %ex{b}_x{h} = vconv.bf16.fp32 %ex{b}_yh{h}")
        for b in idxs:
            for h in range(2):
                e(f"  %ex{b}_xe{h} = vadd.16 %ex{b}_x{h}, %ex{b}_e7_{h}")
            e(f"  %ex{b}_yx = concat(%ex{b}_x0, %ex{b}_x1) : ({X}, {X}) -> {Y}")
            for q in range(4):
                e(f"  %ex{b}_vk{q} = vlda.acc {scratch}, 256")
            e(f"  %ex{b}_vk = concat(%ex{b}_vk0, %ex{b}_vk1, %ex{b}_vk2, %ex{b}_vk3) : ({M1}, {M1}, {M1}, {M1}) -> {M4}")
            e(f"  %ex{b}_v = mma.bf16bf16.m8n8k1 %ex{b}_vk, %ex{b}_yx, %yk, %cf")
        for b in idxs:
            for h in range(2):
                e(f"  %ex{b}_pa{h} = vlda.ups.2x.x-to-c.unsigned %sh23, {scratch}, {(b % 2) * 128 + 64 * h}")
                e(f"  %ex{b}_vh{h} = slice %ex{b}_v[{2 * h}] : {M4} -> {M2}")
                e(f"  %ex{b}_vb{h} = vconv.bf16.fp32 %ex{b}_vh{h}")
        for b in idxs:
            e(f"  %ex{b}_e_acc = concat(%ex{b}_pa0, %ex{b}_pa1) : ({M2}, {M2}) -> {M4}")
            e(f"  %ex{b}_yv = concat(%ex{b}_vb0, %ex{b}_vb1) : ({X}, {X}) -> {Y}")
            e(f"  %ex{b}_yxe = concat(%ex{b}_xe0, %ex{b}_xe1) : ({X}, {X}) -> {Y}")
            e(f"  %ex{b}_p = mms.bf16.y-y %ex{b}_e_acc, %ex{b}_yxe, %ex{b}_yv, %cf")
            p_outs.append(f"%ex{b}_p")
    return p_outs


def _emit_qk_softmax_half_fn(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Compute QK over 16 keys (K always at slot 0 = k_base+0), run 2x2-interleaved core_exp2,
    and push 4 BFP16EBS8 P fragments (s00, s10, s01, s11) into p_base + p_off.
    """
    e = lines.append
    M1, M4 = "reg<aie2p.mbms>", "reg<aie2p.mbms x4>"
    X, Y = "reg<aie2p.vec256 x2>", "reg<aie2p.vec256 x4>"
    ka3_hi = _f32_bits(EXP_A2) >> 16
    b1_bits = _f32_bits(EXP_B1)
    e(
        f"low.func.def target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%q_buf: reg<aie2p.ep>, %k_buf: reg<aie2p.ep>, "
        "%c_buf: reg<aie2p.ep>, %p_base: reg<aie2p.ep>, %p_off: reg<aie2p.er>, "
        "%scratch: reg<aie2p.ep>) asm {"
    )
    e("  %p_mod = mov.modifier %p_off")
    e("  %p_buf = padda.modifier %p_base, %p_mod")
    e("  %ctrl = mova.i32 780")
    e("  set.rounding 12")
    e("  set.saturation 0")
    for rb in range(2):
        for q in range(4):
            e(f"  %c{rb}_q{q} = vlda.acc %c_buf, {rb * 256 + q * 64}")
        e(f"  %c{rb}_init = concat(%c{rb}_q0, %c{rb}_q1, %c{rb}_q2, %c{rb}_q3) : ({M1}, {M1}, {M1}, {M1}) -> {M4}")

    e("  %ap0_i = mov.load-fifo.pointer %q_buf")
    e("  %apos0_i = mova.fifo.position 0")
    e("  %ap_init, %af_init, %apos_init = vlda.fill.512.empty %ap0_i, %apos0_i")
    e("  %kp0_i = mov.load-fifo.pointer %k_buf")
    e("  %kpos0_i = mova.fifo.position 0")
    e("  %kp_init, %kf_init, %kpos_init = vldb.fill.512.empty %kp0_i, %kpos0_i")
    cur_ap, cur_af, cur_apos = "%ap_init", "%af_init", "%apos_init"
    cur_kp, cur_kf, cur_kpos = "%kp_init", "%kf_init", "%kpos_init"

    k_steps = 32

    def pop_one(s: int) -> tuple[str, str, str, str]:
        nonlocal cur_ap, cur_af, cur_apos, cur_kp, cur_kf, cur_kpos
        aop = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
        kop = "vldb.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %q0_{s}, %ap0_{s}, %af0_{s}, %apos0_{s} = {aop} {cur_ap}, {cur_af}, {cur_apos}")
        e(f"  %k0_{s}, %kp0_{s}, %kf0_{s}, %kpos0_{s} = {kop} {cur_kp}, {cur_kf}, {cur_kpos}")
        e(f"  %q1_{s}, %ap1_{s}, %af1_{s}, %apos1_{s} = vlda.pop.bfp16ebs8 %ap0_{s}, %af0_{s}, %apos0_{s}")
        e(f"  %k1_{s}, %kp1_{s}, %kf1_{s}, %kpos1_{s} = vldb.pop.bfp16ebs8 %kp0_{s}, %kf0_{s}, %kpos0_{s}")
        cur_ap, cur_af, cur_apos = f"%ap1_{s}", f"%af1_{s}", f"%apos1_{s}"
        cur_kp, cur_kf, cur_kpos = f"%kp1_{s}", f"%kf1_{s}", f"%kpos1_{s}"
        if s % 4 == 3 and s + 1 < k_steps:
            e(f"  %eap_{s}, %eaf_{s}, %eapos_{s} = vlda.fill.512 {cur_ap}, {cur_af}, {cur_apos}")
            e(f"  %ekp_{s}, %ekf_{s}, %ekpos_{s} = vldb.fill.512 {cur_kp}, {cur_kf}, {cur_kpos}")
            cur_ap, cur_af, cur_apos = f"%eap_{s}", f"%eaf_{s}", f"%eapos_{s}"
            cur_kp, cur_kf, cur_kpos = f"%ekp_{s}", f"%ekf_{s}", f"%ekpos_{s}"
        return f"%q0_{s}", f"%q1_{s}", f"%k0_{s}", f"%k1_{s}"

    buf = {0: pop_one(0), 1: pop_one(1)}
    s00, s01, s10, s11 = "%c0_init", "%c0_init", "%c1_init", "%c1_init"
    for s in range(k_steps):
        if s + 2 < k_steps:
            buf[s + 2] = pop_one(s + 2)
        q0, q1, k0, k1 = buf.pop(s)
        e(f"  %s00_{s} = mma.bfp16ebs8.m8n8k8 {s00}, {q0}, {k0}, %ctrl")
        e(f"  %s01_{s} = mma.bfp16ebs8.m8n8k8 {s01}, {q0}, {k1}, %ctrl")
        e(f"  %s10_{s} = mma.bfp16ebs8.m8n8k8 {s10}, {q1}, {k0}, %ctrl")
        e(f"  %s11_{s} = mma.bfp16ebs8.m8n8k8 {s11}, {q1}, {k1}, %ctrl")
        s00, s01, s10, s11 = f"%s00_{s}", f"%s01_{s}", f"%s10_{s}", f"%s11_{s}"

    e("  %cf = mova.i32 60")
    e("  %sh23 = mov.shift 23")
    e("  %sh7 = mov.shift 7")
    e("  %sh0 = mov.shift 0")
    e("  %sklo = mov.i32 17152")
    e("  %skhi = mov.i32 17278")
    e("  %ske = mov.i32 48511")
    e("  %sone = mov.i32 16256")
    e(f"  %ska3 = mov.i32 {ka3_hi}")
    e(f"  %sb1 = mov.i32 {b1_bits}")
    e("  %vb_const = vbcst.32 %sb1")
    e("  vst.512.f32x16 %vb_const, %scratch, 256")
    e("  %klo = vbcst.16 %sklo")
    e("  %khi = vbcst.16 %skhi")
    e("  %ke = vbcst.16 %ske")
    e("  %one0 = vbcst.16 %sone")
    e("  %one1 = vbcst.16 %sone")
    e(f"  %yo = concat(%one0, %one1) : ({X}, {X}) -> {Y}")
    e("  %ka30 = vbcst.16 %ska3")
    e("  %ka31 = vbcst.16 %ska3")
    e(f"  %yk = concat(%ka30, %ka31) : ({X}, {X}) -> {Y}")

    p_outs = _emit_exp2_4x_interleaved(e, (s00, s10, s01, s11), "%scratch")

    e("  %sl = vlda.store-fifo.low512 %p_buf, 0")
    e("  %sf0 = vlda.store-fifo.high512 %p_buf, %sl, 64")
    e("  %sp0 = copy %p_buf : reg<aie2p.ep> -> reg<aie2p.mpfs>")
    e("  %sq0 = mova.fifo.store.position 0")
    sf, sp, sq = "%sf0", "%sp0", "%sq0"
    for idx, pval in enumerate(p_outs):
        e(f"  %sf{idx + 1}, %sp{idx + 1}, %sq{idx + 1} = vst.push.bfp16ebs8.from.fp32 {sf}, {pval}, {sp}, {sq}")
        sf, sp, sq = f"%sf{idx + 1}", f"%sp{idx + 1}", f"%sq{idx + 1}"
    e(f"  %sff, %spf, %sqf = vst.flush.512 {sf}, {sp}, {sq}")
    e("  return")
    e("}")
    e("")


def _emit_l_update_fn(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Update F32 l_acc[0..1] (at o_buf+16384) over 32 keys (8 P frags in p_buf+0 and p_buf+320)."""
    e = lines.append
    M1, M4 = "reg<aie2p.mbms>", "reg<aie2p.mbms x4>"
    e(
        f"low.func.def target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%p_buf: reg<aie2p.ep>, %ones_buf: reg<aie2p.ep>, %o_buf: reg<aie2p.ep>, %is_first: reg<aie2p.er>) asm {"
    )
    e("  %ctrl = mova.i32 780")
    e("  set.rounding 12")
    e("  %m16384 = mov.i32 16384")
    e("  %moff = mov.modifier %m16384")
    e("  %l_ptr = padda.modifier %o_buf, %moff")
    e("  %m320 = mova.modifier 320")
    e("  %p_lo = copy %p_buf : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %p_hi = padda.modifier %p_buf, %m320")

    e("  %op0 = mov.load-fifo.pointer %ones_buf")
    e("  %opos0 = mova.fifo.position 0")
    e("  %op1, %of1, %opos1 = vldb.fill.512.empty %op0, %opos0")
    e("  %ones, %op2, %of2, %opos2 = vldb.pop.bfp16ebs8.buffered64 %op1, %of1, %opos1")

    for half_i, p_src in enumerate(("%p_lo", "%p_hi")):
        e(f"  %ap{half_i}_0 = mov.load-fifo.pointer {p_src}")
        e(f"  %apos{half_i}_0 = mova.fifo.position 0")
        e(f"  %ap{half_i}_1, %af{half_i}_1, %apos{half_i}_1 = vlda.fill.512.empty %ap{half_i}_0, %apos{half_i}_0")
        e(f"  %p0_{2 * half_i}, %ap{half_i}_2, %af{half_i}_2, %apos{half_i}_2 = vlda.pop.bfp16ebs8.buffered64 %ap{half_i}_1, %af{half_i}_1, %apos{half_i}_1")
        e(f"  %p1_{2 * half_i}, %ap{half_i}_3, %af{half_i}_3, %apos{half_i}_3 = vlda.pop.bfp16ebs8 %ap{half_i}_2, %af{half_i}_2, %apos{half_i}_2")
        e(f"  %p0_{2 * half_i + 1}, %ap{half_i}_4, %af{half_i}_4, %apos{half_i}_4 = vlda.pop.bfp16ebs8 %ap{half_i}_3, %af{half_i}_3, %apos{half_i}_3")
        e(f"  %p1_{2 * half_i + 1}, %ap{half_i}_5, %af{half_i}_5, %apos{half_i}_5 = vlda.pop.bfp16ebs8 %ap{half_i}_4, %af{half_i}_4, %apos{half_i}_4")

    e("  %z0 = mov.short 0")
    e("  %cond = ne %is_first, %z0")
    e("  low.cond_br %cond, ^first, ^acc : reg<aie2p.er>")
    e("^first:")
    e("  %fl0_0 = mmul.bfp16ebs8.m8n8k8 %p0_0, %ones, %ctrl")
    e("  %fl1_0 = mmul.bfp16ebs8.m8n8k8 %p1_0, %ones, %ctrl")
    e(f"  low.br ^merge(%fl0_0: {M4}, %fl1_0: {M4})")
    e("^acc:")
    for rb in range(2):
        for q in range(4):
            e(f"  %al{rb}_q{q} = vlda.acc %l_ptr, {rb * 256 + q * 64}")
        e(f"  %al{rb}_in = concat(%al{rb}_q0, %al{rb}_q1, %al{rb}_q2, %al{rb}_q3) : ({M1}, {M1}, {M1}, {M1}) -> {M4}")
    e("  %al0_0 = mma.bfp16ebs8.m8n8k8 %al0_in, %p0_0, %ones, %ctrl")
    e("  %al1_0 = mma.bfp16ebs8.m8n8k8 %al1_in, %p1_0, %ones, %ctrl")
    e(f"  low.br ^merge(%al0_0: {M4}, %al1_0: {M4})")
    e(f"^merge(%l0_0: {M4}, %l1_0: {M4}):")
    for kb in range(1, 4):
        e(f"  %l0_{kb} = mma.bfp16ebs8.m8n8k8 %l0_{kb - 1}, %p0_{kb}, %ones, %ctrl")
        e(f"  %l1_{kb} = mma.bfp16ebs8.m8n8k8 %l1_{kb - 1}, %p1_{kb}, %ones, %ctrl")
    for rb in range(2):
        for q in range(4):
            e(f"  %sl{rb}_q{q} = slice %l{rb}_3[{q}] : {M4} -> {M1}")
            e(f"  vst.acc %sl{rb}_q{q}, %l_ptr, {rb * 256 + q * 64}")
    e("  return")
    e("}")
    e("")


def _emit_pv_half_fn(lines: list[str], core_sym: str, fn_name: str, is_first_step: bool) -> None:
    """Compute O[8 dim-strips] += P[16x32] @ V_half[32x128] in full F32 (V always at slot 1 = kv_base+4608)."""
    e = lines.append
    M1, M4 = "reg<aie2p.mbms>", "reg<aie2p.mbms x4>"
    e(
        f"low.func.def target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%p_buf: reg<aie2p.ep>, %kv_base: reg<aie2p.ep>, "
        "%o_base: reg<aie2p.ep>, %o_off: reg<aie2p.er>) asm {"
    )
    e(f"  %v_off_s = mov.i32 {REC_BYTES}")
    e("  %v_mod = mov.modifier %v_off_s")
    e("  %v_buf = padda.modifier %kv_base, %v_mod")
    e("  %o_mod = mov.modifier %o_off")
    e("  %o_buf = padda.modifier %o_base, %o_mod")
    e("  %ctrl = mova.i32 780")
    e("  set.rounding 12")
    e("  %m320 = mova.modifier 320")
    e("  %p_lo = copy %p_buf : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %p_hi = padda.modifier %p_buf, %m320")
    e("  %m256 = mova.modifier 256")
    if not is_first_step:
        e("  %o_ld = copy %o_buf : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %o_st = copy %o_buf : reg<aie2p.ep> -> reg<aie2p.ep>")
    cur_ld = "%o_ld"
    cur_st = "%o_st"

    def emit_ld(tag: str) -> str:
        nonlocal cur_ld
        for q in range(4):
            e(f"  %{tag}_q{q} = vlda.acc {cur_ld}, {q * 64}")
        e(f"  %{tag} = concat(%{tag}_q0, %{tag}_q1, %{tag}_q2, %{tag}_q3) : ({M1}, {M1}, {M1}, {M1}) -> {M4}")
        nxt = f"%old_{tag}"
        e(f"  {nxt} = padda.modifier {cur_ld}, %m256")
        cur_ld = nxt
        return f"%{tag}"

    def emit_st(tag: str, val: str) -> None:
        nonlocal cur_st
        for q in range(4):
            e(f"  %{tag}_q{q} = slice {val}[{q}] : {M4} -> {M1}")
            e(f"  vst.acc %{tag}_q{q}, {cur_st}, {q * 64}")
        nxt = f"%ost_{tag}"
        e(f"  {nxt} = padda.modifier {cur_st}, %m256")
        cur_st = nxt

    e("  %vp0_i = mov.load-fifo.pointer %v_buf")
    e("  %vpos0_i = mova.fifo.position 0")
    e("  %vp_cur, %vf_cur, %vpos_cur = vldb.fill.512.empty %vp0_i, %vpos0_i")
    cur_vp, cur_vf, cur_vpos = "%vp_cur", "%vf_cur", "%vpos_cur"

    for ds in range(8):
        if not is_first_step:
            c00 = emit_ld(f"d{ds}_c00")
            c01 = emit_ld(f"d{ds}_c01")
            c10 = emit_ld(f"d{ds}_c10")
            c11 = emit_ld(f"d{ds}_c11")
        else:
            c00 = c01 = c10 = c11 = ""

        # Pre-fill p_lo before kb=0
        e(f"  %ap_d{ds}_h0_0 = mov.load-fifo.pointer %p_lo")
        e(f"  %apos_d{ds}_h0_0 = mova.fifo.position 0")
        e(f"  %ap_d{ds}_h0_1, %af_d{ds}_h0_1, %apos_d{ds}_h0_1 = vlda.fill.512.empty %ap_d{ds}_h0_0, %apos_d{ds}_h0_0")
        cur_ap, cur_af, cur_apos = f"%ap_d{ds}_h0_1", f"%af_d{ds}_h0_1", f"%apos_d{ds}_h0_1"

        for half_i in range(2):
            for sub in range(2):
                kb = 2 * half_i + sub
                tag = f"d{ds}_k{kb}"
                aop = "vlda.pop.bfp16ebs8.buffered64" if (sub == 0) else "vlda.pop.bfp16ebs8"
                vop = "vldb.pop.bfp16ebs8.buffered64" if (kb == 0) else "vldb.pop.bfp16ebs8"
                e(f"  %p0_{tag}, %ap0_{tag}, %af0_{tag}, %apos0_{tag} = {aop} {cur_ap}, {cur_af}, {cur_apos}")
                e(f"  %v0_{tag}, %vp0_{tag}, %vf0_{tag}, %vpos0_{tag} = {vop} {cur_vp}, {cur_vf}, {cur_vpos}")
                e(f"  %p1_{tag}, %ap1_{tag}, %af1_{tag}, %apos1_{tag} = vlda.pop.bfp16ebs8 %ap0_{tag}, %af0_{tag}, %apos0_{tag}")
                e(f"  %v1_{tag}, %vp1_{tag}, %vf1_{tag}, %vpos1_{tag} = vldb.pop.bfp16ebs8 %vp0_{tag}, %vf0_{tag}, %vpos0_{tag}")
                cur_ap, cur_af, cur_apos = f"%ap1_{tag}", f"%af1_{tag}", f"%apos1_{tag}"
                cur_vp, cur_vf, cur_vpos = f"%vp1_{tag}", f"%vf1_{tag}", f"%vpos1_{tag}"
                # Overlap p_hi fill with kb=1 MMAs, and next V fill with kb=3 MMAs!
                if kb == 1:
                    e(f"  %ap_d{ds}_h1_0 = mov.load-fifo.pointer %p_hi")
                    e(f"  %apos_d{ds}_h1_0 = mova.fifo.position 0")
                    e(f"  %ap_d{ds}_h1_1, %af_d{ds}_h1_1, %apos_d{ds}_h1_1 = vlda.fill.512.empty %ap_d{ds}_h1_0, %apos_d{ds}_h1_0")
                    cur_ap, cur_af, cur_apos = f"%ap_d{ds}_h1_1", f"%af_d{ds}_h1_1", f"%apos_d{ds}_h1_1"
                if kb == 3 and ds + 1 < 8:
                    e(f"  %evp_{tag}, %evf_{tag}, %evpos_{tag} = vldb.fill.512 {cur_vp}, {cur_vf}, {cur_vpos}")
                    cur_vp, cur_vf, cur_vpos = f"%evp_{tag}", f"%evf_{tag}", f"%evpos_{tag}"
                if is_first_step and kb == 0:
                    e(f"  %o00_{tag} = mmul.bfp16ebs8.m8n8k8 %p0_{tag}, %v0_{tag}, %ctrl")
                    e(f"  %o01_{tag} = mmul.bfp16ebs8.m8n8k8 %p0_{tag}, %v1_{tag}, %ctrl")
                    e(f"  %o10_{tag} = mmul.bfp16ebs8.m8n8k8 %p1_{tag}, %v0_{tag}, %ctrl")
                    e(f"  %o11_{tag} = mmul.bfp16ebs8.m8n8k8 %p1_{tag}, %v1_{tag}, %ctrl")
                else:
                    e(f"  %o00_{tag} = mma.bfp16ebs8.m8n8k8 {c00}, %p0_{tag}, %v0_{tag}, %ctrl")
                    e(f"  %o01_{tag} = mma.bfp16ebs8.m8n8k8 {c01}, %p0_{tag}, %v1_{tag}, %ctrl")
                    e(f"  %o10_{tag} = mma.bfp16ebs8.m8n8k8 {c10}, %p1_{tag}, %v0_{tag}, %ctrl")
                    e(f"  %o11_{tag} = mma.bfp16ebs8.m8n8k8 {c11}, %p1_{tag}, %v1_{tag}, %ctrl")
                c00, c01, c10, c11 = f"%o00_{tag}", f"%o01_{tag}", f"%o10_{tag}", f"%o11_{tag}"

        emit_st(f"sd{ds}_c00", c00)
        emit_st(f"sd{ds}_c01", c01)
        emit_st(f"sd{ds}_c10", c10)
        emit_st(f"sd{ds}_c11", c11)

    e("  return")
    e("}")
    e("")


def emit_npu_attn_module(symbol: str, n_keys: int = 4096, m_batches: int = 24) -> str:
    """Emit a single-dispatch 32-core AIE2P FlashAttention kernel module for m_batches x 512 qrows."""
    assert n_keys >= 64 and n_keys % 32 == 0, f"n_keys must be >= 64 and multiple of 32, got {n_keys}"
    assert m_batches >= 1
    n_k_steps = n_keys // 32
    kv_recs_per_batch = 2 * n_k_steps
    kv_total_recs = m_batches * kv_recs_per_batch
    qc_total_recs = m_batches * QC_RECS_PER_BATCH
    pfx = symbol
    arr_sym = f"{pfx}_array"
    core_sym = f"{pfx}_core"
    tr = f"tile<{REC_I32}xi32>"
    to_own = f"tile<{O_STRIDE_I32}xi32>"
    to_peer = f"tile<{PEER_CHUNK_I32}xi32>"

    L: list[str] = []
    e = L.append

    e(f"aie2p.target<array> @{arr_sym}")
    e(f"aie2p.target<core> @{core_sym}")
    e("")

    _emit_qk_softmax_half_fn(L, core_sym, f"{pfx}_qk_softmax_half")
    _emit_l_update_fn(L, core_sym, f"{pfx}_l_update")
    _emit_pv_half_fn(L, core_sym, f"{pfx}_pv_half_first", is_first_step=True)
    _emit_pv_half_fn(L, core_sym, f"{pfx}_pv_half_acc", is_first_step=False)

    e(f"func.def inline @{pfx}_init_ones(%ones_buf: buffer) {{")
    e("  %orig = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c8 = index.constant 8 : index")
    e("  %c9 = index.constant 9 : index")
    e("  %e127 = scalar.constant 127 : i8")
    e("  %m64 = scalar.constant 64 : i8")
    e("  %ov = buffer.view %ones_buf[%orig] : buffer -> view<128xi8>")
    e("  scf.for %row = [%c0 to %c8 step %c1] {")
    e("    %rb = index.mul %row, %c9 : index")
    e("    view.store %e127, %ov[%rb] : i8, view<128xi8>")
    e("    scf.for %j = [%c1 to %c9 step %c1] {")
    e("      %idx = index.add %rb, %j : index")
    e("      view.store %m64, %ov[%idx] : i8, view<128xi8>")
    e("    }")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @{pfx}_ns_sync(%tx: channel<tile<1xi32>>, %rx: channel<tile<1xi32>>) {{")
    e("  %w, %wp = channel.reserve %tx : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
    e("  channel.publish %w : write<tile<1xi32>>")
    e("  %r, %rp = channel.acquire %rx : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
    e("  channel.release %r : read<tile<1xi32>>")
    e("  func.return")
    e("}")
    e("")

    # Periodic Shim DMA ingress for interleaved KV (2 * n_k_steps records repeated m_batches times)
    e(f"func.def inline @{pfx}_kv_ingress(%input: buffer, %base_off: offset, %mt_ch: channel<{tr}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %total = index.constant {kv_total_recs} : index")
    if m_batches > 1:
        e(f"  %period = index.constant {kv_recs_per_batch} : index")
        e(f"  %rec_b = index.constant {REC_BYTES} : index")
    else:
        e(f"  %rec_b = index.constant {REC_BYTES} : offset")
    e("  scf.for %rec = [%c0 to %total step %c1] {")
    if m_batches > 1:
        e("    %idx = index.rem %rec, %period : index")
        e("    %rel_i = index.mul %idx, %rec_b : index")
        e("    %rel = index.cast %rel_i : index to offset")
    else:
        e("    %rel = index.scale %rec, %rec_b : index, offset -> offset")
    e("    %off = index.add %base_off, %rel : offset")
    e(f"    %ext = buffer.view %input[%off] : buffer -> view<{REC_I32}xi32>")
    e(f"    %wr, %dst = channel.reserve %mt_ch : channel<{tr}> -> (write<{tr}>, view<{REC_I32}xi32>)")
    e(
        f"    %cp = kernel.async.copy %ext to %dst {{cache_scope = workgroup, "
        f"cache_temporal = regular, direction = global_to_workgroup}} : "
        f"view<{REC_I32}xi32> to view<{REC_I32}xi32> -> kernel.async.token"
    )
    e("    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %grp {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %wr : write<{tr}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Sequential Shim DMA ingress for QC (20 * m_batches records)
    e(f"func.def inline @{pfx}_qc_ingress(%input: buffer, %base_off: offset, %mt_ch: channel<{tr}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %total = index.constant {qc_total_recs} : index")
    e(f"  %rec_b = index.constant {REC_BYTES} : offset")
    e("  scf.for %rec = [%c0 to %total step %c1] {")
    e("    %rel = index.scale %rec, %rec_b : index, offset -> offset")
    e("    %off = index.add %base_off, %rel : offset")
    e(f"    %ext = buffer.view %input[%off] : buffer -> view<{REC_I32}xi32>")
    e(f"    %wr, %dst = channel.reserve %mt_ch : channel<{tr}> -> (write<{tr}>, view<{REC_I32}xi32>)")
    e(
        f"    %cp = kernel.async.copy %ext to %dst {{cache_scope = workgroup, "
        f"cache_temporal = regular, direction = global_to_workgroup}} : "
        f"view<{REC_I32}xi32> to view<{REC_I32}xi32> -> kernel.async.token"
    )
    e("    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %grp {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %wr : write<{tr}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    def emit_dist16(fn_name: str, total_recs: int) -> None:
        dst_sig = ", ".join(f"%d{i}: channel<{tr}>" for i in range(16))
        fan_ty = ", ".join(f"read<{tr}>" for _ in range(16))
        e(f"func.def inline @{fn_name}(%src: channel<{tr}>, {dst_sig}) {{")
        e("  %c0 = index.constant 0 : index")
        e("  %c1 = index.constant 1 : index")
        e(f"  %total = index.constant {total_recs} : index")
        e("  scf.for %rec = [%c0 to %total step %c1] {")
        e(f"    %rd, %pay = channel.acquire %src : channel<{tr}> -> (read<{tr}>, view<{REC_I32}xi32>)")
        e(f"    {', '.join(f'%r{i}' for i in range(16))} = channel.fanout %rd : read<{tr}> -> ({fan_ty})")
        for i in range(16):
            e(f"    %w{i}, %p{i} = channel.reserve %d{i} : channel<{tr}> -> (write<{tr}>, view<{REC_I32}xi32>)")
        for i in range(16):
            e(f"    channel.copy %r{i} -> %w{i} : read<{tr}>, write<{tr}>")
        e("  }")
        e("  func.return")
        e("}")
        e("")

    emit_dist16(f"{pfx}_kv_dist16", kv_total_recs)
    emit_dist16(f"{pfx}_qc_dist16", qc_total_recs)

    def emit_worker(fn_name: str, is_owner: bool) -> None:
        out_sig = (
            f"%o_own_ch: channel<{to_own}>, %o_nbr_ch: channel<{to_peer}>, "
            f"%o_dram: buffer, %o_own_base: offset, %o_nbr_base: offset"
            if is_owner
            else f"%o_peer_ch: channel<{to_peer}>"
        )
        e(
            f"func.def inline @{fn_name}("
            f"%kv_own_ch: channel<{tr}>, %kv_own_buf: buffer, %kv_nbr_buf: buffer, "
            f"%qc_own_ch: channel<{tr}>, "
            f"%ns_tx: channel<tile<1xi32>>, %ns_rx: channel<tile<1xi32>>, "
            f"%ns_par: index, %id_in_h: index, "
            f"%q_buf: buffer, %c_buf: buffer, %p_buf: buffer, %scratch: buffer, %ones_buf: buffer, "
            f"%o_buf: buffer, {out_sig}) {{"
        )
        e("  %orig = index.constant 0 : offset")
        e("  %c0 = index.constant 0 : index")
        e("  %c1 = index.constant 1 : index")
        e("  %c4 = index.constant 4 : index")
        e("  %c8 = index.constant 8 : index")
        e("  %c16 = index.constant 16 : index")
        e(f"  %c72 = index.constant {REC_I32 // 16} : index")
        e("  %c128 = index.constant 128 : index")
        e(f"  %mb_cnt = index.constant {m_batches} : index")
        e(f"  %nk = index.constant {n_k_steps} : index")
        e("  %p_hi_b = index.constant 320 : index")
        e("  %o_hi_b = index.constant 8192 : index")
        e("  %ns_other = index.sub %c1, %ns_par : index")
        e("  %p_own_off = index.mul %ns_par, %p_hi_b : index")
        e("  %p_nbr_off = index.mul %ns_other, %p_hi_b : index")
        e("  %p_own_i32 = index.cast %p_own_off : index to i32")
        e("  %p_nbr_i32 = index.cast %p_nbr_off : index to i32")
        e("  %o_own_off = index.mul %ns_par, %o_hi_b : index")
        e("  %o_nbr_off = index.mul %ns_other, %o_hi_b : index")
        e("  %o_own_i32 = index.cast %o_own_off : index to i32")
        e("  %o_nbr_i32 = index.cast %o_nbr_off : index to i32")
        e("  %c_rec_me = index.div %id_in_h, %c4 : index")
        e("  %c_sub_me = index.rem %id_in_h, %c4 : index")
        e("  %c_src_base = index.mul %c_sub_me, %c128 : index")
        e(f"  %q_i32 = buffer.view %q_buf[%orig] : buffer -> view<{REC_I32}xi32>")
        e("  %c_i32 = buffer.view %c_buf[%orig] : buffer -> view<128xi32>")
        e(f"  func.call @{pfx}_init_ones(%ones_buf) : (buffer)")

        if is_owner:
            e(f"  %o_mb_b = index.constant {O_STRIDE_BYTES} : offset")
            e(f"  %chk_b = index.constant {PEER_CHUNK_BYTES} : offset")
            e(f"  %n_chks = index.constant {PEER_CHUNKS} : index")
        else:
            e(f"  %n_chks = index.constant {PEER_CHUNKS} : index")
            e(f"  %chk_i32 = index.constant {PEER_CHUNK_I32} : index")
            e(f"  %n16 = index.constant {PEER_CHUNK_I32 // 16} : index")
            e(f"  %o_i32 = buffer.view %o_buf[%orig] : buffer -> view<{O_STRIDE_I32}xi32>")

        e("  scf.for %mb = [%c0 to %mb_cnt step %c1] {")
        # 1) Receive 16 Q + 4 C_pack records on qc_own_ch (S2MM #1)
        e("    scf.for %qi = [%c0 to %c16 step %c1] {")
        e(f"      %qr, %qv = channel.acquire %qc_own_ch : channel<{tr}> -> (read<{tr}>, view<{REC_I32}xi32>)")
        e("      %is_me = index.cmp eq, %qi, %id_in_h : index")
        e("      scf.if %is_me {")
        e("        scf.for %vi = [%c0 to %c72 step %c1] {")
        e("          %vo = index.mul %vi, %c16 : index")
        e(f"          %vv = vector.load %qv[%vo] : view<{REC_I32}xi32> -> vector<16xi32>")
        e(f"          vector.store %vv, %q_i32[%vo] : vector<16xi32>, view<{REC_I32}xi32>")
        e("        }")
        e("      }")
        e(f"      channel.release %qr : read<{tr}>")
        e("    }")
        e("    scf.for %cri = [%c0 to %c4 step %c1] {")
        e(f"      %cr, %cv = channel.acquire %qc_own_ch : channel<{tr}> -> (read<{tr}>, view<{REC_I32}xi32>)")
        e("      %is_c = index.cmp eq, %cri, %c_rec_me : index")
        e("      scf.if %is_c {")
        e("        scf.for %ci = [%c0 to %c8 step %c1] {")
        e("          %co = index.mul %ci, %c16 : index")
        e("          %cs = index.add %c_src_base, %co : index")
        e(f"          %cvv = vector.load %cv[%cs] : view<{REC_I32}xi32> -> vector<16xi32>")
        e("          vector.store %cvv, %c_i32[%co] : vector<16xi32>, view<128xi32>")
        e("        }")
        e("      }")
        e(f"      channel.release %cr : read<{tr}>")
        e("    }")

        # 2) Interleaved K (slot 0) / V (slot 1) ping-pong loop over n_k_steps!
        def emit_k_step(ind: str, is_first: bool) -> None:
            pv_fn = f"{pfx}_pv_half_first" if is_first else f"{pfx}_pv_half_acc"
            first_i32 = "1" if is_first else "0"
            tag = "f" if is_first else "a"
            # Acquire K (always slot 0 = kv_buf + 0); DMA fills V into slot 1 concurrently!
            e(f"{ind}%kr_{tag}, %kv_{tag} = channel.acquire %kv_own_ch : channel<{tr}> -> (read<{tr}>, view<{REC_I32}xi32>)")
            e(f"{ind}low.invoke @{pfx}_qk_softmax_half(%q_buf, %kv_own_buf, %c_buf, %p_buf, %p_own_i32, %scratch) : (buffer, buffer, buffer, buffer, i32, buffer)")
            e(f"{ind}func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
            e(f"{ind}low.invoke @{pfx}_qk_softmax_half(%q_buf, %kv_nbr_buf, %c_buf, %p_buf, %p_nbr_i32, %scratch) : (buffer, buffer, buffer, buffer, i32, buffer)")
            e(f"{ind}func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
            e(f"{ind}channel.release %kr_{tag} : read<{tr}>")
            e(f"{ind}%lf_{tag} = scalar.constant {first_i32} : i32")
            e(f"{ind}low.invoke @{pfx}_l_update(%p_buf, %ones_buf, %o_buf, %lf_{tag}) : (buffer, buffer, buffer, i32)")
            # Acquire V (always slot 1 = kv_buf + 4608); DMA fills next K into slot 0 concurrently!
            e(f"{ind}%vr_{tag}, %vv_{tag} = channel.acquire %kv_own_ch : channel<{tr}> -> (read<{tr}>, view<{REC_I32}xi32>)")
            e(f"{ind}low.invoke @{pv_fn}(%p_buf, %kv_own_buf, %o_buf, %o_own_i32) : (buffer, buffer, buffer, i32)")
            e(f"{ind}func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
            e(f"{ind}low.invoke @{pv_fn}(%p_buf, %kv_nbr_buf, %o_buf, %o_nbr_i32) : (buffer, buffer, buffer, i32)")
            e(f"{ind}func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
            e(f"{ind}channel.release %vr_{tag} : read<{tr}>")

        emit_k_step("    ", is_first=True)
        e("    scf.for %step = [%c1 to %nk step %c1] {")
        emit_k_step("      ", is_first=False)
        e("    }")

        # 3) Egress O_l_buf (17,408 B) per m_batch
        if is_owner:
            e("    %mb_o = index.scale %mb, %o_mb_b : index, offset -> offset")
            e("    %p_own = index.add %o_own_base, %mb_o : offset")
            e("    %p_nbr = index.add %o_nbr_base, %mb_o : offset")
            e(f"    %ow0, %ov0 = channel.reserve %o_own_ch : channel<{to_own}> -> (write<{to_own}>, view<{O_STRIDE_I32}xi32>)")
            e(f"    channel.publish %ow0 : write<{to_own}>")
            e(f"    %rd0, %s0 = channel.acquire %o_own_ch : channel<{to_own}> -> (read<{to_own}>, view<{O_STRIDE_I32}xi32>)")
            e(f"    %d0 = buffer.view %o_dram[%p_own] : buffer -> view<{O_STRIDE_I32}xi32>")
            e(
                f"    %cp0 = kernel.async.copy %s0 to %d0 {{cache_scope = workgroup, "
                f"cache_temporal = regular, direction = workgroup_to_global}} : "
                f"view<{O_STRIDE_I32}xi32> to view<{O_STRIDE_I32}xi32> -> kernel.async.token"
            )
            e("    %g0 = kernel.async.group %cp0 : kernel.async.token -> kernel.async.group")
            e("    kernel.async.wait %g0 {newer_groups = 0} : kernel.async.group")
            e(f"    channel.release %rd0 : read<{to_own}>")
            e("    scf.for %chk = [%c0 to %n_chks step %c1] {")
            e("      %mo = index.scale %chk, %chk_b : index, offset -> offset")
            e("      %no = index.add %p_nbr, %mo : offset")
            e(f"      %rd1, %s1 = channel.acquire %o_nbr_ch : channel<{to_peer}> -> (read<{to_peer}>, view<{PEER_CHUNK_I32}xi32>)")
            e(f"      %d1 = buffer.view %o_dram[%no] : buffer -> view<{PEER_CHUNK_I32}xi32>")
            e(
                f"      %cp1 = kernel.async.copy %s1 to %d1 {{cache_scope = workgroup, "
                f"cache_temporal = regular, direction = workgroup_to_global}} : "
                f"view<{PEER_CHUNK_I32}xi32> to view<{PEER_CHUNK_I32}xi32> -> kernel.async.token"
            )
            e("      %g1 = kernel.async.group %cp1 : kernel.async.token -> kernel.async.group")
            e("      kernel.async.wait %g1 {newer_groups = 0} : kernel.async.group")
            e(f"      channel.release %rd1 : read<{to_peer}>")
            e("    }")
        else:
            e("    scf.for %chk = [%c0 to %n_chks step %c1] {")
            e("      %mb_off = index.mul %chk, %chk_i32 : index")
            e(f"      %ow, %ov = channel.reserve %o_peer_ch : channel<{to_peer}> -> (write<{to_peer}>, view<{PEER_CHUNK_I32}xi32>)")
            e("      scf.for %qi = [%c0 to %n16 step %c1] {")
            e("        %qo = index.mul %qi, %c16 : index")
            e("        %si = index.add %mb_off, %qo : index")
            e(f"        %vq = vector.load %o_i32[%si] : view<{O_STRIDE_I32}xi32> -> vector<16xi32>")
            e(f"        vector.store %vq, %ov[%qo] : vector<16xi32>, view<{PEER_CHUNK_I32}xi32>")
            e("      }")
            e(f"      channel.publish %ow : write<{to_peer}>")
            e("    }")

        e("  }")
        e("  func.return")
        e("}")
        e("")

    emit_worker(f"{pfx}_worker_owner", True)
    emit_worker(f"{pfx}_worker_peer", False)

    e(f"pipeline.def<kernel> public retain target(@{arr_sym}) @{symbol}() run(%qc_arg: buffer, %kv_arg: buffer, %o_arg: buffer) {{")
    e("  %qc_u, %kv_u, %o_u = buffer.assume.noalias %qc_arg, %kv_arg, %o_arg : buffer, buffer, buffer")
    e("  %qc_d, %kv_d, %o_d = buffer.assume.alignment %qc_u, %kv_u, %o_u {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %orig = index.constant 0 : offset")
    for k_i in range(16):
        e(f"  %c{k_i} = index.constant {k_i} : index")
    e(f"  %mt4_sz = index.constant {4 * REC_BYTES} : offset")
    e(f"  %kv2_sz = index.constant {2 * REC_BYTES} : offset")
    e(f"  %q_sz = index.constant {REC_BYTES} : offset")
    e("  %c_sz = index.constant 512 : offset")
    e("  %p_sz = index.constant 640 : offset")
    e("  %scr_sz = index.constant 384 : offset")
    e("  %ones_sz = index.constant 128 : offset")
    e(f"  %o_sz = index.constant {O_STRIDE_BYTES} : offset")
    e(f"  %op2_sz = index.constant {2 * PEER_CHUNK_BYTES} : offset")
    e("  %s1_sz = index.constant 4 : offset")

    # 4 MemTile channels: col 0=KV_lo, col 1=KV_hi, col 2=QC_lo, col 3=QC_hi
    for col in range(4):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_b_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %mt4_sz : buffer")
        e(f"  %mt_v_{col} = buffer.view %mt_b_{col}[%orig] : buffer -> view<4x{REC_I32}xi32>")
        e(f"  %mt_c_{col} = channel.bind<fifo> %mt_v_{col}, %c4 : view<4x{REC_I32}xi32>, index -> channel<{tr}>")

    # Core SRAM: Bank 0 (~8 KB: Q, C, P, scratch, ones, sync, peer_out),
    # Bank 1 (9.2 KB KV2 + 9.2 KB QC2), Banks 2..3 (17.4 KB O_l) -> total ~43.8 KB <= 64 KB!
    for col in range(8):
        for r in range(4):
            e(f"  %cp_{col}_{r} = pipeline.memory<workgroup>[{col}, {r + 2}] : pool")
            e(f"  %qb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %q_sz : buffer")
            e(f"  %cb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %c_sz : buffer")
            e(f"  %pb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %p_sz : buffer")
            e(f"  %scrb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %scr_sz : buffer")
            e(f"  %onb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %ones_sz : buffer")
            e(f"  %sb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %s1_sz : buffer")
            e(f"  %sv_{col}_{r} = buffer.view %sb_{col}_{r}[%orig] : buffer -> view<1x1xi32>")
            e(f"  %sc_{col}_{r} = channel.bind<fifo> %sv_{col}_{r}, %c1 : view<1x1xi32>, index -> channel<tile<1xi32>>")
            if r in (1, 3):
                e(f"  %opb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{(r // 2) * 2}) align(64) %op2_sz : buffer")
                e(f"  %opv_{col}_{r} = buffer.view %opb_{col}_{r}[%orig] : buffer -> view<2x{PEER_CHUNK_I32}xi32>")
                e(f"  %opc_{col}_{r} = channel.bind<fifo> %opv_{col}_{r}, %c2 : view<2x{PEER_CHUNK_I32}xi32>, index -> channel<{to_peer}>")
            e(f"  %kvb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %kv2_sz : buffer")
            e(f"  %kvv_{col}_{r} = buffer.view %kvb_{col}_{r}[%orig] : buffer -> view<2x{REC_I32}xi32>")
            e(f"  %kvc_{col}_{r} = channel.bind<fifo> %kvv_{col}_{r}, %c2 : view<2x{REC_I32}xi32>, index -> channel<{tr}>")
            e(f"  %qcb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %kv2_sz : buffer")
            e(f"  %qcv_{col}_{r} = buffer.view %qcb_{col}_{r}[%orig] : buffer -> view<2x{REC_I32}xi32>")
            e(f"  %qcc_{col}_{r} = channel.bind<fifo> %qcv_{col}_{r}, %c2 : view<2x{REC_I32}xi32>, index -> channel<{tr}>")
            e(f"  %ob_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %o_sz : buffer")
            if r in (0, 2):
                e(f"  %ov_{col}_{r} = buffer.view %ob_{col}_{r}[%orig] : buffer -> view<1x{O_STRIDE_I32}xi32>")
                e(f"  %oc_{col}_{r} = channel.bind<fifo> %ov_{col}_{r}, %c1 : view<1x{O_STRIDE_I32}xi32>, index -> channel<{to_own}>")

    kv_half_bytes = kv_recs_per_batch * REC_BYTES
    qc_half_bytes = qc_total_recs * REC_BYTES
    e("  %off_kvlo = index.constant 0 : offset")
    e(f"  %off_kvhi = index.constant {kv_half_bytes} : offset")
    e("  %off_qclo = index.constant 0 : offset")
    e(f"  %off_qchi = index.constant {qc_half_bytes} : offset")

    ch16_ty = ", ".join(f"channel<{tr}>" for _ in range(16))
    for h, (col, off_sym) in enumerate(((0, "%off_kvlo"), (1, "%off_kvhi"))):
        e(
            f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ "
            f"func.call @{pfx}_kv_ingress(%kv_d, {off_sym}, %mt_c_{col}) : (buffer, offset, channel<{tr}>) }}"
        )
        dsts = ", ".join(f"%kvc_{c}_{rr}" for c in range(8) for rr in (h, h + 2))
        e(
            f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ "
            f"func.call @{pfx}_kv_dist16(%mt_c_{col}, {dsts}) : (channel<{tr}>, {ch16_ty}) }}"
        )
    for h, (col, off_sym) in enumerate(((2, "%off_qclo"), (3, "%off_qchi"))):
        e(
            f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ "
            f"func.call @{pfx}_qc_ingress(%qc_d, {off_sym}, %mt_c_{col}) : (buffer, offset, channel<{tr}>) }}"
        )
        dsts = ", ".join(f"%qcc_{c}_{rr}" for c in range(8) for rr in (h, h + 2))
        e(
            f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ "
            f"func.call @{pfx}_qc_dist16(%mt_c_{col}, {dsts}) : (channel<{tr}>, {ch16_ty}) }}"
        )

    for col in range(8):
        for r in range(4):
            nbr = r ^ 1
            par = "%c0" if (r % 2 == 0) else "%c1"
            id_in_h = f"%c{col * 2 + (r // 2)}"
            if r in (0, 2):
                o0 = (col * 4 + r) * m_batches * O_STRIDE_BYTES
                o1 = (col * 4 + nbr) * m_batches * O_STRIDE_BYTES
                e(f"  %oo_{col}_{r} = index.constant {o0} : offset")
                e(f"  %oo_{col}_{nbr} = index.constant {o1} : offset")
                e(
                    f"  pipeline.strand workers([{col}, {r + 2}], [1, 1], [1, 1]) {{ "
                    f"func.call @{pfx}_worker_owner("
                    f"%kvc_{col}_{r}, %kvb_{col}_{r}, %kvb_{col}_{nbr}, %qcc_{col}_{r}, "
                    f"%sc_{col}_{r}, %sc_{col}_{nbr}, {par}, {id_in_h}, "
                    f"%qb_{col}_{r}, %cb_{col}_{r}, %pb_{col}_{r}, %scrb_{col}_{r}, %onb_{col}_{r}, "
                    f"%ob_{col}_{r}, %oc_{col}_{r}, %opc_{col}_{nbr}, %o_d, %oo_{col}_{r}, %oo_{col}_{nbr}) : "
                    f"(channel<{tr}>, buffer, buffer, channel<{tr}>, "
                    f"channel<tile<1xi32>>, channel<tile<1xi32>>, index, index, "
                    f"buffer, buffer, buffer, buffer, buffer, "
                    f"buffer, channel<{to_own}>, channel<{to_peer}>, buffer, offset, offset) }}"
                )
            else:
                e(
                    f"  pipeline.strand workers([{col}, {r + 2}], [1, 1], [1, 1]) {{ "
                    f"func.call @{pfx}_worker_peer("
                    f"%kvc_{col}_{r}, %kvb_{col}_{r}, %kvb_{col}_{nbr}, %qcc_{col}_{r}, "
                    f"%sc_{col}_{r}, %sc_{col}_{nbr}, {par}, {id_in_h}, "
                    f"%qb_{col}_{r}, %cb_{col}_{r}, %pb_{col}_{r}, %scrb_{col}_{r}, %onb_{col}_{r}, "
                    f"%ob_{col}_{r}, %opc_{col}_{r}) : "
                    f"(channel<{tr}>, buffer, buffer, channel<{tr}>, "
                    f"channel<tile<1xi32>>, channel<tile<1xi32>>, index, index, "
                    f"buffer, buffer, buffer, buffer, buffer, "
                    f"buffer, channel<{to_peer}>) }}"
                )

    e("}")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate single-dispatch 32-core AIE2P NPU FlashAttention kernels.")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--symbol", type=str, default="npu_attn_kv1_4k")
    ap.add_argument("--n-keys", type=int, default=4096)
    ap.add_argument("--m-batches", type=int, default=24)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    src = emit_npu_attn_module(symbol=args.symbol, n_keys=args.n_keys, m_batches=args.m_batches)
    out_path = args.out_dir / f"{args.symbol}.loom"
    out_path.write_text(src)
    print(f"Generated {out_path} ({len(src)} B)")


if __name__ == "__main__":
    main()
