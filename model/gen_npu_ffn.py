#!/usr/bin/env python3
"""Generator for clean 32-core (8-col x 4-row) AIE2P BFP16 FFN kernels on Loom 0.3.

Generates two production kernels with zero unsafe compiler flags, zero low-level
array assembly, and zero cascade:
  1. @npu_ffn_swiglu: Fused FFN Gate + Up + SiLU*Up -> BFP16EBS8 H
     Computes H = encode_bfp16(silu(A @ W_gate^T) * (A @ W_up^T))
     with H written directly in the exact tiled BFP16EBS8 A-input layout
     consumed by @npu_ffn_down (zero GPU repacking between Gate/Up and Down).
  2. @npu_ffn_down: FFN Down projection -> BF16 C_down
     Computes C_down = bf16(H @ W_down^T) directly from @npu_ffn_swiglu's H.

Exact hardware-verified layouts (TM_core=128, TN_core=64, TK=128, a_strip=32):
  - 4 compute rows (y=2..5) own M/4 = 128 tokens each (M = 512 total).
  - 8 compute cols (x=0..7) own 64 output cols per panel (N_panel = 512 total).
  - BFP16EBS8 8x8 fragment = 72 bytes = 8 blocks x [exp_u8, m0..m7 i8].
  - A layout in DRAM:
      [row 0..3][kc 0..K/128-1][as 0..3][mp 0..1][k_step 0..15][half 0..1][72 B]
      where row*128 + as*32 + mp*16 + half*8 + r0 is token index,
      and kc*128 + k_step*8 + k0 is K index.
  - W layout in DRAM:
      [col 0..7][panel 0..n_panels-1][kc 0..K/128-1][np 0..3][k_step 0..15][half 0..1][72 B]
      For @npu_ffn_swiglu (n_panels = I_npu / 256):
        np in {0, 1} holds Gate cols panel*256 + col*32 + [0..31],
        np in {2, 3} holds Up   cols panel*256 + col*32 + [0..31].
      For @npu_ffn_down (n_panels = H_out / 512):
        np in {0..3} holds Down cols panel*512 + col*64 + [0..63].
  - H output layout of @npu_ffn_swiglu:
      Identical to @npu_ffn_down's A layout for K = I_npu!
      Each panel writes 256 K-features (cols 0..3 -> kc = 2*panel, cols 4..7 -> kc = 2*panel+1).
      Each core writes 8 records (as 0..3, mp 0..1) of 576 B = [k_step 0..3][half 0..1][72 B]
      directly into the 2304 B mp-pair slice at sub-offset (col % 4) * 576 B.
  - C output layout of @npu_ffn_down (bf16):
      [col 0..7][row 0..3][panel 0..n_panels-1][m16 0..7][np 0..3][q 0..3][64 bf16]
      where q=0: rows 0..7 cols 0..7, q=1: rows 0..7 cols 8..15,
            q=2: rows 8..15 cols 0..7, q=3: rows 8..15 cols 8..15 (each 8x8 row-major).
"""
from __future__ import annotations

import argparse
import pathlib


def _emit_mma_row_strip(tk: int, np_cnt: int, fn_name: str, core_target: str) -> list[str]:
    """Emit low.func.def inline core microkernel: 16 rows x (16*np_cnt) cols over TK."""
    assert tk % 32 == 0 and tk >= 32
    groups = tk // 32
    L: list[str] = []
    e = L.append
    e(f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_target}) @{fn_name}(")
    e("    %a_buf: reg<aie2p.ep>, %a_off: reg<aie2p.er>,")
    e("    %w_buf: reg<aie2p.ep>, %w_off: reg<aie2p.er>,")
    e("    %c_buf: reg<aie2p.ep>, %c_off: reg<aie2p.er>) asm {")
    e("  %ctrl = mova.i32 780")
    e("  %m256 = mova.modifier 256")
    e("  %a_mod = mov.modifier %a_off")
    e("  %a_base = padda.modifier %a_buf, %a_mod")
    e("  %w_mod = mov.modifier %w_off")
    e("  %w_base = padda.modifier %w_buf, %w_mod")
    e("  %c_mod = mov.modifier %c_off")
    e("  %c_ld0 = padda.modifier %c_buf, %c_mod")
    e("  %c_st0 = copy %c_ld0 : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %wp_init = mov.load-fifo.pointer %w_base")
    e("  %wpos_init = mova.fifo.position 0")

    cur_wp, cur_wf, cur_wpos = "%wp_init", None, "%wpos_init"
    cur_cld = "%c_ld0"
    cur_cst = "%c_st0"
    w_first = True

    for np_i in range(np_cnt):
        for idx, cname in enumerate(["c00", "c01", "c10", "c11"]):
            t = f"n{np_i}_{cname}"
            e(f"  %{t}_q0 = vlda.acc {cur_cld}, 0")
            e(f"  %{t}_q1 = vlda.acc {cur_cld}, 64")
            e(f"  %{t}_q2 = vlda.acc {cur_cld}, 128")
            e(f"  %{t}_q3 = vlda.acc {cur_cld}, 192")
            e(
                f"  %{t}_0 = concat(%{t}_q0, %{t}_q1, %{t}_q2, %{t}_q3)"
                " : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>)"
                " -> reg<aie2p.mbms x4>"
            )
            if not (np_i == np_cnt - 1 and idx == 3):
                nxt = f"%c_ld_{np_i}_{idx}"
                e(f"  {nxt} = padda.modifier {cur_cld}, %m256")
                cur_cld = nxt

        e(f"  %ap_n{np_i}_init = mov.load-fifo.pointer %a_base")
        e(f"  %apos_n{np_i}_init = mova.fifo.position 0")
        cur_ap, cur_af, cur_apos = f"%ap_n{np_i}_init", None, f"%apos_n{np_i}_init"
        c00, c01, c10, c11 = (
            f"%n{np_i}_c00_0",
            f"%n{np_i}_c01_0",
            f"%n{np_i}_c10_0",
            f"%n{np_i}_c11_0",
        )

        step = 0
        for g in range(groups):
            tag = f"n{np_i}_g{g}"
            if g == 0:
                e(f"  %afp_{tag}, %aff_{tag}, %afpos_{tag} = vlda.fill.512.empty {cur_ap}, {cur_apos}")
            else:
                e(f"  %afp_{tag}, %aff_{tag}, %afpos_{tag} = vlda.fill.512 {cur_ap}, {cur_af}, {cur_apos}")
            if w_first:
                e(f"  %wfp_{tag}, %wff_{tag}, %wfpos_{tag} = vldb.fill.512.empty {cur_wp}, {cur_wpos}")
                w_first = False
            else:
                e(f"  %wfp_{tag}, %wff_{tag}, %wfpos_{tag} = vldb.fill.512 {cur_wp}, {cur_wf}, {cur_wpos}")
            gap, gaf, gapos = f"%afp_{tag}", f"%aff_{tag}", f"%afpos_{tag}"
            gwp, gwf, gwpos = f"%wfp_{tag}", f"%wff_{tag}", f"%wfpos_{tag}"
            for k in range(4):
                st = f"n{np_i}_s{step}"
                pop_a0 = "vlda.pop.bfp16ebs8.buffered64" if k == 0 else "vlda.pop.bfp16ebs8"
                pop_w0 = "vldb.pop.bfp16ebs8.buffered64" if k == 0 else "vldb.pop.bfp16ebs8"
                e(f"  %a0_{st}, %ap0_{st}, %af0_{st}, %apos0_{st} = {pop_a0} {gap}, {gaf}, {gapos}")
                e(f"  %w0_{st}, %wp0_{st}, %wf0_{st}, %wpos0_{st} = {pop_w0} {gwp}, {gwf}, {gwpos}")
                e(f"  %a1_{st}, %ap1_{st}, %af1_{st}, %apos1_{st} = vlda.pop.bfp16ebs8 %ap0_{st}, %af0_{st}, %apos0_{st}")
                e(f"  %w1_{st}, %wp1_{st}, %wf1_{st}, %wpos1_{st} = vldb.pop.bfp16ebs8 %wp0_{st}, %wf0_{st}, %wpos0_{st}")
                e(f"  %c00_{st} = mma.bfp16ebs8.m8n8k8 {c00}, %a0_{st}, %w0_{st}, %ctrl")
                e(f"  %c01_{st} = mma.bfp16ebs8.m8n8k8 {c01}, %a0_{st}, %w1_{st}, %ctrl")
                e(f"  %c10_{st} = mma.bfp16ebs8.m8n8k8 {c10}, %a1_{st}, %w0_{st}, %ctrl")
                e(f"  %c11_{st} = mma.bfp16ebs8.m8n8k8 {c11}, %a1_{st}, %w1_{st}, %ctrl")
                gap, gaf, gapos = f"%ap1_{st}", f"%af1_{st}", f"%apos1_{st}"
                gwp, gwf, gwpos = f"%wp1_{st}", f"%wf1_{st}", f"%wpos1_{st}"
                c00, c01, c10, c11 = f"%c00_{st}", f"%c01_{st}", f"%c10_{st}", f"%c11_{st}"
                step += 1
            cur_ap, cur_af, cur_apos = gap, gaf, gapos
            cur_wp, cur_wf, cur_wpos = gwp, gwf, gwpos

        for idx, (cname, final) in enumerate([("c00", c00), ("c01", c01), ("c10", c10), ("c11", c11)]):
            t = f"n{np_i}_{cname}"
            for q in range(4):
                e(f"  %{t}_s{q} = slice {final}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
                e(f"  vst.acc %{t}_s{q}, {cur_cst}, {q * 64}")
            if not (np_i == np_cnt - 1 and idx == 3):
                nxt = f"%c_st_{np_i}_{idx}"
                e(f"  {nxt} = padda.modifier {cur_cst}, %m256")
                cur_cst = nxt

    e("  return")
    e("}")
    return L


def emit_npu_gemm_module(
    symbol: str,
    mode: str,
    M: int = 512,
    K: int = 5120,
    N: int = 9216,
    tk: int = 128,
    a_strip: int = 32,
    c_byte_offset: int = 0,
) -> str:
    """Emit a self-contained Loom module for @<symbol>.

    mode == "swiglu":
      N is the number of FFN intermediate features (e.g. 9216, multiple of 256).
      Each panel computes 256 features = 512 output cols (256 gate + 256 up),
      applies exact silu(g)*u = 0.5*g*(1 + tanh(0.5*g))*u, encodes to BFP16EBS8,
      and writes H directly in the exact A-input layout for mode=="down" (K=N).
    mode == "down":
      N is the output width (e.g. 5120, multiple of 512).
      Each panel computes 512 output cols and writes bf16 C_down.
    """
    assert mode in ("swiglu", "down")
    assert M % 64 == 0
    tm_core = M // 4
    tn_core = 64
    assert tm_core % a_strip == 0 and a_strip % 16 == 0
    assert K % tk == 0 and tk % 32 == 0

    if mode == "swiglu":
        assert N % 256 == 0, "I_npu must be a multiple of 256 (8 cols x 32 features)"
        n_panels = N // 256
        kc_out_total = N // 128  # = 2 * n_panels
    else:
        assert N % 512 == 0, "N_out must be a multiple of 512 (8 cols x 64 cols)"
        n_panels = N // 512
        kc_out_total = 0

    a_strips_per_kc = tm_core // a_strip
    mp_per_strip = a_strip // 16
    np_per_w = tn_core // 16  # 4
    k_chunks = K // tk
    m16_cnt = tm_core // 16

    pair_bytes = 18 * tk
    a_rec_bytes = mp_per_strip * pair_bytes
    w_rec_bytes = np_per_w * pair_bytes
    a_rec_i32 = a_rec_bytes // 4
    w_rec_i32 = w_rec_bytes // 4

    a_recs_per_panel = k_chunks * a_strips_per_kc
    a_recs_total = a_recs_per_panel * n_panels
    w_recs_total = k_chunks * n_panels

    c_total_f32 = tm_core * tn_core
    c_buf_bytes = c_total_f32 * 4
    c_row_bytes = np_per_w * 1024  # 16 rows x 64 cols f32 = 4096 B

    if mode == "swiglu":
        # Each m16 (16 rows x 32 features) produces 8 BFP16EBS8 8x8 frags = 576 B = 144xi32.
        # Exact layout inside 576 B: [k_step 0..3][half 0..1][72 B].
        out_rec_bytes = 576
        out_rec_i32 = 144
        out_recs_per_panel = m16_cnt  # 8 for tm_core=128
        # In H buffer (A layout for down with K=N, TK=128, a_strip=32):
        #   row_stride = kc_out_total * a_strips_per_kc * (mp_per_strip * 2304)
        #              = kc_out_total * m16_cnt * 2304
        #   kc_stride  = m16_cnt * 2304
        #   m16_stride = 2304  (4 columns x 576 B)
        #   col_sub_off = (col % 4) * 576
        h_m16_stride = 2304
        h_kc_stride = m16_cnt * h_m16_stride
        h_row_stride = kc_out_total * h_kc_stride
    else:
        # Down: 8 rows x 64 cols bf16 = 1024 B = 256xi32 per record, 2*m16_cnt records/panel.
        out_rec_bytes = 16 * tn_core  # 1024 B
        out_rec_i32 = out_rec_bytes // 4  # 256
        out_rec_bf16 = out_rec_bytes // 2  # 512
        out_recs_per_panel = tm_core // 8  # 16 for tm_core=128
        out_recs_total = out_recs_per_panel * n_panels
        tile_c_bytes = out_recs_total * out_rec_bytes
        col_c_bytes = 4 * tile_c_bytes

    pfx = symbol
    arr_target = f"{pfx}_array"
    core_target = f"{pfx}_core"
    L: list[str] = []
    e = L.append

    e(f"aie2p.target<array> @{arr_target}")
    e(f"aie2p.target<core> @{core_target}")
    e("")

    mma_fn = f"{pfx}_mma_row"
    for line in _emit_mma_row_strip(tk, np_per_w, mma_fn, core_target):
        e(line)
    e("")

    if mode == "swiglu":
        e(f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_target}) @{pfx}_vmul_bf16x64_f32(%a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {{")
        e("  %ctrl = mova.i32 60")
        e("  %alo = slice %a[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e("  %blo = slice %b[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e("  %plo4 = vmul.bf16x32 %alo, %blo, %ctrl")
        e("  %plo = slice %plo4[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e("  %ahi = slice %a[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e("  %bhi = slice %b[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e("  %phi4 = vmul.bf16x32 %ahi, %bhi, %ctrl")
        e("  %phi = slice %phi4[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e("  %res = concat(%plo, %phi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        e("  return %res")
        e("}")
        e("")

    # Ring helpers
    for tag, rbytes, ri32 in [
        ("a", a_rec_bytes, a_rec_i32),
        ("w", w_rec_bytes, w_rec_i32),
        ("out", out_rec_bytes, out_rec_i32),
    ]:
        e(f"func.def inline @{pfx}_make_ring_{tag}(%memory: pool, %capacity: index) -> (buffer, channel<tile<{ri32}xi32>>) {{")
        e("  %origin = index.constant 0 : offset")
        e(f"  %rec_bytes = index.constant {rbytes} : index")
        e("  %total_idx = index.mul %capacity, %rec_bytes : index")
        e("  %total_bytes = index.cast %total_idx : index to offset")
        e("  %storage = buffer.alloca<workgroup> pool(%memory) align(64) %total_bytes : buffer")
        e(f"  %slots = buffer.view %storage[%origin] : buffer -> view<[%capacity]x{ri32}xi32>")
        e(f"  %ch = channel.bind<fifo> %slots, %capacity : view<[%capacity]x{ri32}xi32>, index -> channel<tile<{ri32}xi32>>")
        e(f"  func.return %storage, %ch : buffer, channel<tile<{ri32}xi32>>")
        e("}")
        e("")

    # Periodic ingress A
    row_a_bytes = a_recs_per_panel * a_rec_bytes
    e(f"func.def inline @{pfx}_ingress_a(%input: buffer, %records: channel<tile<{a_rec_i32}xi32>>, %row: index) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %total = index.constant {a_recs_total} : index")
    e(f"  %period = index.constant {a_recs_per_panel} : index")
    e(f"  %rec_bytes = index.constant {a_rec_bytes} : index")
    e(f"  %row_stride = index.constant {row_a_bytes} : index")
    e("  %row_base = index.mul %row, %row_stride : index")
    e("  scf.for %rec = [%c0 to %total step %c1] {")
    if n_panels > 1:
        e("    %a_idx = index.rem %rec, %period : index")
        e("    %rel = index.mul %a_idx, %rec_bytes : index")
    else:
        e("    %rel = index.mul %rec, %rec_bytes : index")
    e("    %byte_idx = index.add %row_base, %rel : index")
    e("    %offset = index.cast %byte_idx : index to offset")
    e(f"    %ext = buffer.view %input[%offset] : buffer -> view<{a_rec_i32}xi32>")
    e(f"    %wr, %dst = channel.reserve %records : channel<tile<{a_rec_i32}xi32>> -> (write<tile<{a_rec_i32}xi32>>, view<{a_rec_i32}xi32>)")
    e(f"    %cp = kernel.async.copy %ext to %dst {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_rec_i32}xi32> to view<{a_rec_i32}xi32> -> kernel.async.token")
    e("    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %grp {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %wr : write<tile<{a_rec_i32}xi32>>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # Linear ingress W
    col_w_bytes = w_recs_total * w_rec_bytes
    e(f"func.def inline @{pfx}_ingress_w(%input: buffer, %records: channel<tile<{w_rec_i32}xi32>>, %col: index) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %total = index.constant {w_recs_total} : index")
    e(f"  %rec_bytes = index.constant {w_rec_bytes} : index")
    e(f"  %col_stride = index.constant {col_w_bytes} : index")
    e("  %col_base = index.mul %col, %col_stride : index")
    e("  scf.for %rec = [%c0 to %total step %c1] {")
    e("    %rel = index.mul %rec, %rec_bytes : index")
    e("    %byte_idx = index.add %col_base, %rel : index")
    e("    %offset = index.cast %byte_idx : index to offset")
    e(f"    %ext = buffer.view %input[%offset] : buffer -> view<{w_rec_i32}xi32>")
    e(f"    %wr, %dst = channel.reserve %records : channel<tile<{w_rec_i32}xi32>> -> (write<tile<{w_rec_i32}xi32>>, view<{w_rec_i32}xi32>)")
    e(f"    %cp = kernel.async.copy %ext to %dst {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{w_rec_i32}xi32> to view<{w_rec_i32}xi32> -> kernel.async.token")
    e("    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %grp {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %wr : write<tile<{w_rec_i32}xi32>>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # 8-way multicast A
    dst_args8 = ", ".join(f"%d{i}: channel<tile<{a_rec_i32}xi32>>" for i in range(8))
    e(f"func.def inline @{pfx}_dist8_a(%src: channel<tile<{a_rec_i32}xi32>>, {dst_args8}) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %total = index.constant {a_recs_total} : index")
    e("  scf.for %rec = [%c0 to %total step %c1] {")
    e(f"    %rd, %pay = channel.acquire %src : channel<tile<{a_rec_i32}xi32>> -> (read<tile<{a_rec_i32}xi32>>, view<{a_rec_i32}xi32>)")
    rds8 = ", ".join(f"%r{i}" for i in range(8))
    rd_tys8 = ", ".join(f"read<tile<{a_rec_i32}xi32>>" for _ in range(8))
    e(f"    {rds8} = channel.fanout %rd : read<tile<{a_rec_i32}xi32>> -> ({rd_tys8})")
    for i in range(8):
        e(f"    %w{i}, %p{i} = channel.reserve %d{i} : channel<tile<{a_rec_i32}xi32>> -> (write<tile<{a_rec_i32}xi32>>, view<{a_rec_i32}xi32>)")
    for i in range(8):
        e(f"    channel.copy %r{i} -> %w{i} : read<tile<{a_rec_i32}xi32>>, write<tile<{a_rec_i32}xi32>>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    # 4-way multicast W
    dst_args4 = ", ".join(f"%d{i}: channel<tile<{w_rec_i32}xi32>>" for i in range(4))
    e(f"func.def inline @{pfx}_dist4_w(%src: channel<tile<{w_rec_i32}xi32>>, {dst_args4}) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %total = index.constant {w_recs_total} : index")
    e("  scf.for %rec = [%c0 to %total step %c1] {")
    e(f"    %rd, %pay = channel.acquire %src : channel<tile<{w_rec_i32}xi32>> -> (read<tile<{w_rec_i32}xi32>>, view<{w_rec_i32}xi32>)")
    rds4 = ", ".join(f"%r{i}" for i in range(4))
    rd_tys4 = ", ".join(f"read<tile<{w_rec_i32}xi32>>" for _ in range(4))
    e(f"    {rds4} = channel.fanout %rd : read<tile<{w_rec_i32}xi32>> -> ({rd_tys4})")
    for i in range(4):
        e(f"    %w{i}, %p{i} = channel.reserve %d{i} : channel<tile<{w_rec_i32}xi32>> -> (write<tile<{w_rec_i32}xi32>>, view<{w_rec_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<tile<{w_rec_i32}xi32>>, write<tile<{w_rec_i32}xi32>>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    def emit_compute(fn_name: str, is_egress_owner: bool) -> None:
        if is_egress_owner:
            e(f"func.def inline @{fn_name}(%a_buf: buffer, %a_ch: channel<tile<{a_rec_i32}xi32>>, %w_buf: buffer, %w_ch: channel<tile<{w_rec_i32}xi32>>, %c_own: channel<tile<{out_rec_i32}xi32>>, %c_nbr: channel<tile<{out_rec_i32}xi32>>, %c_out: buffer, %col: index, %row: index) {{")
        else:
            e(f"func.def inline @{fn_name}(%a_buf: buffer, %a_ch: channel<tile<{a_rec_i32}xi32>>, %w_buf: buffer, %w_ch: channel<tile<{w_rec_i32}xi32>>, %c_ch: channel<tile<{out_rec_i32}xi32>>) {{")
        e("  %origin = index.constant 0 : offset")
        e("  %c0 = index.constant 0 : index")
        e("  %c1 = index.constant 1 : index")
        e("  %c2 = index.constant 2 : index")
        e("  %c4 = index.constant 4 : index")
        e("  %c64 = index.constant 64 : index")
        e(f"  %pair_b = index.constant {pair_bytes} : index")
        e(f"  %a_rec_b = index.constant {a_rec_bytes} : index")
        e(f"  %w_rec_b = index.constant {w_rec_bytes} : index")
        e(f"  %c_row_b = index.constant {c_row_bytes} : index")
        e(f"  %n_panels = index.constant {n_panels} : index")
        e(f"  %a_strips = index.constant {a_strips_per_kc} : index")
        e(f"  %mp_cnt = index.constant {mp_per_strip} : index")
        e(f"  %k_chunks = index.constant {k_chunks} : index")
        e(f"  %c_bytes = index.constant {c_buf_bytes} : offset")

        if mode == "swiglu":
            e("  %half_b = vector.splatf 0.5 : vector<64xbf16>")
            e("  %one_v = vector.splatf 1.0 : vector<64xf32>")
            e("  %schema = encoding.define #encoding.operand<element_format=bfp16ebs8, payload_elements=64, payload_packing=target_fragment, payload_registers=18, rounding=flush_subnormal> : encoding<schema>")
            e(f"  %m16_cnt = index.constant {m16_cnt} : index")
            e("  %c1024 = index.constant 1024 : index")
            if is_egress_owner:
                e(f"  %h_m16_stride = index.constant {h_m16_stride} : index")
                e(f"  %h_kc_stride = index.constant {h_kc_stride} : index")
                e(f"  %h_row_stride = index.constant {h_row_stride} : index")
                e("  %c576 = index.constant 576 : index")
                e("  %col_kc_hi = index.div %col, %c4 : index")
                e("  %col_in_kc = index.rem %col, %c4 : index")
                e("  %col_sub_b = index.mul %col_in_kc, %c576 : index")
                e("  %row_base0 = index.mul %row, %h_row_stride : index")
                e("  %tile_base = index.add %row_base0, %col_sub_b : index")
                e("  %nbr_base = index.add %tile_base, %h_row_stride : index")
        else:
            e(f"  %c_recs_p = index.constant {out_recs_per_panel} : index")
            e(f"  %c_rec_f32 = index.constant {out_rec_bf16} : index")
            e(f"  %q_cnt = index.constant {out_rec_bf16 // 64} : index")
            if is_egress_owner:
                e(f"  %c_rec_bytes = index.constant {out_rec_bytes} : index")
                e(f"  %tile_stride = index.constant {tile_c_bytes} : index")
                e(f"  %col_stride = index.constant {col_c_bytes} : index")
                e(f"  %c_base_off = index.constant {c_byte_offset} : index")
                e("  %col_base0 = index.mul %col, %col_stride : index")
                e("  %col_base = index.add %c_base_off, %col_base0 : index")
                e("  %row_off = index.mul %row, %tile_stride : index")
                e("  %tile_base = index.add %col_base, %row_off : index")
                e("  %nbr_base = index.add %tile_base, %tile_stride : index")

        e("  %c_storage = buffer.alloca<private> align(64) %c_bytes : buffer")
        e(f"  %c_flat_view = buffer.view %c_storage[%origin] : buffer -> view<{c_total_f32}xf32>")
        e("  %z64 = vector.splatf 0.0 : vector<64xf32>")
        e(f"  %c_zero_cnt = index.constant {c_total_f32 // 64} : index")
        ch_name = "%c_own" if is_egress_owner else "%c_ch"

        e("  %final_wslot, %final_aslot = scf.for %panel = [%c0 to %n_panels step %c1](%wslot_p = %c0 : index, %aslot_p = %c0 : index) -> (index, index) {")
        if is_egress_owner:
            if mode == "swiglu":
                e("    %p2 = index.mul %panel, %c2 : index")
                e("    %kc_out = index.add %p2, %col_kc_hi : index")
                e("    %kc_out_b = index.mul %kc_out, %h_kc_stride : index")
                e("    %p_base0 = index.add %tile_base, %kc_out_b : index")
                e("    %p_base1 = index.add %nbr_base, %kc_out_b : index")
            else:
                e("    %panel_rec0 = index.mul %panel, %c_recs_p : index")

        # Zero C accumulators
        e("    scf.for %zi = [%c0 to %c_zero_cnt step %c1] {")
        e("      %zoff = index.mul %zi, %c64 : index")
        e(f"      vector.store %z64, %c_flat_view[%zoff] : vector<64xf32>, view<{c_total_f32}xf32>")
        e("    }")

        # Main K reduction loop
        e("    %wslot_end, %aslot_end = scf.for %kc = [%c0 to %k_chunks step %c1](%wslot = %wslot_p : index, %aslot_k = %aslot_p : index) -> (index, index) {")
        e(f"      %w_rd, %w_i32 = channel.acquire %w_ch : channel<tile<{w_rec_i32}xi32>> -> (read<tile<{w_rec_i32}xi32>>, view<{w_rec_i32}xi32>)")
        e("      %w_slot_b = index.mul %wslot, %w_rec_b : index")
        e("      %w_off_i32 = index.cast %w_slot_b : index to i32")
        e("      %aslot_next = scf.for %as = [%c0 to %a_strips step %c1](%aslot = %aslot_k : index) -> (index) {")
        e("        %as_m0 = index.mul %as, %mp_cnt : index")
        e(f"        %a_rd, %a_i32 = channel.acquire %a_ch : channel<tile<{a_rec_i32}xi32>> -> (read<tile<{a_rec_i32}xi32>>, view<{a_rec_i32}xi32>)")
        e("        %a_slot_b = index.mul %aslot, %a_rec_b : index")
        if mp_per_strip == 1:
            e("        %a_off_i32 = index.cast %a_slot_b : index to i32")
            e("        %c_byte_off = index.mul %as_m0, %c_row_b : index")
            e("        %c_off_i32 = index.cast %c_byte_off : index to i32")
            e(f"        low.invoke @{mma_fn}(%a_buf, %a_off_i32, %w_buf, %w_off_i32, %c_storage, %c_off_i32) : (buffer, i32, buffer, i32, buffer, i32)")
        else:
            e("        scf.for %mp = [%c0 to %mp_cnt step %c1] {")
            e("          %a_pair_off = index.mul %mp, %pair_b : index")
            e("          %a_byte_off = index.add %a_slot_b, %a_pair_off : index")
            e("          %a_off_i32 = index.cast %a_byte_off : index to i32")
            e("          %m_idx = index.add %as_m0, %mp : index")
            e("          %c_byte_off = index.mul %m_idx, %c_row_b : index")
            e("          %c_off_i32 = index.cast %c_byte_off : index to i32")
            e(f"          low.invoke @{mma_fn}(%a_buf, %a_off_i32, %w_buf, %w_off_i32, %c_storage, %c_off_i32) : (buffer, i32, buffer, i32, buffer, i32)")
            e("        }")
        e(f"        channel.release %a_rd : read<tile<{a_rec_i32}xi32>>")
        e("        %aslot_p1 = index.add %aslot, %c1 : index")
        e("        %aslot_mod = index.rem %aslot_p1, %c2 : index")
        e("        scf.yield %aslot_mod : index")
        e("      }")
        e(f"      channel.release %w_rd : read<tile<{w_rec_i32}xi32>>")
        e("      %wslot_p1 = index.add %wslot, %c1 : index")
        e("      %wslot_mod = index.rem %wslot_p1, %c2 : index")
        e("      scf.yield %wslot_mod, %aslot_next : index, index")
        e("    }")

        # Epilogue + egress
        if mode == "swiglu":
            # For each m16 (0..7): C[m16] has 1024 f32 = 4 np-tiles x 4 8x8 blocks (256 f32 each):
            #   np=0 (Gate cols 0..15):  offset +0   (q0: h0 c0, q1: h0 c1, q2: h1 c0, q3: h1 c1)
            #   np=1 (Gate cols 16..31): offset +256 (q0: h0 c2, q1: h0 c3, q2: h1 c2, q3: h1 c3)
            #   np=2 (Up   cols 0..15):  offset +512
            #   np=3 (Up   cols 16..31): offset +768
            # Desired H output order for this 576B record = [k_step 0..3][half 0..1][72 B]:
            #   blk 0 (k0, h0): gate +0,   up +512  -> dst byte 0
            #   blk 1 (k0, h1): gate +128, up +640  -> dst byte 72
            #   blk 2 (k1, h0): gate +64,  up +576  -> dst byte 144
            #   blk 3 (k1, h1): gate +192, up +704  -> dst byte 216
            #   blk 4 (k2, h0): gate +256, up +768  -> dst byte 288
            #   blk 5 (k2, h1): gate +384, up +896  -> dst byte 360
            #   blk 6 (k3, h0): gate +320, up +832  -> dst byte 432
            #   blk 7 (k3, h1): gate +448, up +960  -> dst byte 504
            e("    scf.for %m16 = [%c0 to %m16_cnt step %c1] {")
            e("      %m16_f = index.mul %m16, %c1024 : index")
            e(f"      %c_wr, %c_dst_i32 = channel.reserve {ch_name} : channel<tile<{out_rec_i32}xi32>> -> (write<tile<{out_rec_i32}xi32>>, view<{out_rec_i32}xi32>)")
            e("      %c_dst_i8 = view.bitcast %c_dst_i32 : view<144xi32> -> view<576xi8>")
            blk_map = [
                (0, 512, 0),
                (128, 640, 72),
                (64, 576, 144),
                (192, 704, 216),
                (256, 768, 288),
                (384, 896, 360),
                (320, 832, 432),
                (448, 960, 504),
            ]
            # Encode and store 2 blocks at a time (144 B per pair) so only 2 encoded
            # fragments are live simultaneously -> 0 spills, ~5 KB code, <1s compile!
            for pair_i in range(4):
                for sub_i in range(2):
                    bi = pair_i * 2 + sub_i
                    goff, uoff, _ = blk_map[bi]
                    e(f"      %go_{bi} = index.constant {goff} : index")
                    e(f"      %uo_{bi} = index.constant {uoff} : index")
                    e(f"      %gi_{bi} = index.add %m16_f, %go_{bi} : index")
                    e(f"      %ui_{bi} = index.add %m16_f, %uo_{bi} : index")
                    e(f"      %vg_{bi} = vector.load %c_flat_view[%gi_{bi}] : view<{c_total_f32}xf32> -> vector<64xf32>")
                    e(f"      %vu_{bi} = vector.load %c_flat_view[%ui_{bi}] : view<{c_total_f32}xf32> -> vector<64xf32>")
                    e(f"      %vg_b_{bi} = vector.fptrunc<daz> %vg_{bi} : vector<64xf32> to vector<64xbf16>")
                    e(f"      %hg_{bi} = low.invoke @{pfx}_vmul_bf16x64_f32(%vg_b_{bi}, %half_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
                    e(f"      %th_{bi} = vector.tanhf<afn> %hg_{bi} : vector<64xf32>")
                    e(f"      %s0_{bi} = vector.addf %th_{bi}, %one_v : vector<64xf32>")
                    e(f"      %hg_b_{bi} = vector.fptrunc<daz> %hg_{bi} : vector<64xf32> to vector<64xbf16>")
                    e(f"      %s0_b_{bi} = vector.fptrunc<daz> %s0_{bi} : vector<64xf32> to vector<64xbf16>")
                    e(f"      %vu_b_{bi} = vector.fptrunc<daz> %vu_{bi} : vector<64xf32> to vector<64xbf16>")
                    e(f"      %s1_{bi} = low.invoke @{pfx}_vmul_bf16x64_f32(%hg_b_{bi}, %s0_b_{bi}) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
                    e(f"      %s1_b_{bi} = vector.fptrunc<daz> %s1_{bi} : vector<64xf32> to vector<64xbf16>")
                    e(f"      %vh_{bi} = low.invoke @{pfx}_vmul_bf16x64_f32(%s1_b_{bi}, %vu_b_{bi}) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
                    e(f"      %eh_{bi} = vector.encode %vh_{bi} using %schema : vector<64xf32>, encoding<schema> -> vector<72xi8>")
                b0, b1 = pair_i * 2, pair_i * 2 + 1
                e(f"      %p_{pair_i} = vector.concat<0> %eh_{b0}, %eh_{b1} : vector<72xi8>, vector<72xi8> -> vector<144xi8>")
                e(f"      vector.store %p_{pair_i}, %c_dst_i8[{pair_i * 144}] : vector<144xi8>, view<576xi8>")
            e(f"      channel.publish %c_wr : write<tile<{out_rec_i32}xi32>>")
            if is_egress_owner:
                e(f"      %c_rd0, %c_src0 = channel.acquire %c_own : channel<tile<{out_rec_i32}xi32>> -> (read<tile<{out_rec_i32}xi32>>, view<{out_rec_i32}xi32>)")
                e(f"      %c_rd1, %c_src1 = channel.acquire %c_nbr : channel<tile<{out_rec_i32}xi32>> -> (read<tile<{out_rec_i32}xi32>>, view<{out_rec_i32}xi32>)")
                e("      %m16_b = index.mul %m16, %h_m16_stride : index")
                e("      %byte_b0 = index.add %p_base0, %m16_b : index")
                e("      %off_b0 = index.cast %byte_b0 : index to offset")
                e(f"      %ext_c0 = buffer.view %c_out[%off_b0] : buffer -> view<{out_rec_i32}xi32>")
                e(f"      %cp_c0 = kernel.async.copy %c_src0 to %ext_c0 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_rec_i32}xi32> to view<{out_rec_i32}xi32> -> kernel.async.token")
                e("      %grp_c0 = kernel.async.group %cp_c0 : kernel.async.token -> kernel.async.group")
                e("      kernel.async.wait %grp_c0 {newer_groups = 0} : kernel.async.group")
                e("      %byte_b1 = index.add %p_base1, %m16_b : index")
                e("      %off_b1 = index.cast %byte_b1 : index to offset")
                e(f"      %ext_c1 = buffer.view %c_out[%off_b1] : buffer -> view<{out_rec_i32}xi32>")
                e(f"      %cp_c1 = kernel.async.copy %c_src1 to %ext_c1 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_rec_i32}xi32> to view<{out_rec_i32}xi32> -> kernel.async.token")
                e("      %grp_c1 = kernel.async.group %cp_c1 : kernel.async.token -> kernel.async.group")
                e("      kernel.async.wait %grp_c1 {newer_groups = 0} : kernel.async.group")
                e(f"      channel.release %c_rd0 : read<tile<{out_rec_i32}xi32>>")
                e(f"      channel.release %c_rd1 : read<tile<{out_rec_i32}xi32>>")
            e("    }")
        else:
            e("    scf.for %rec_in = [%c0 to %c_recs_p step %c1] {")
            e("      %src_base = index.mul %rec_in, %c_rec_f32 : index")
            if is_egress_owner:
                e("      %rec_idx = index.add %panel_rec0, %rec_in : index")
            e(f"      %c_wr, %c_dst_i32 = channel.reserve {ch_name} : channel<tile<{out_rec_i32}xi32>> -> (write<tile<{out_rec_i32}xi32>>, view<{out_rec_i32}xi32>)")
            e(f"      %c_dst_bf16 = view.bitcast %c_dst_i32 : view<{out_rec_i32}xi32> -> view<{out_rec_bf16}xbf16>")
            e("      scf.for %q = [%c0 to %q_cnt step %c1] {")
            e("        %q_off = index.mul %q, %c64 : index")
            e("        %src_off = index.add %src_base, %q_off : index")
            e(f"        %vf = vector.load %c_flat_view[%src_off] : view<{c_total_f32}xf32> -> vector<64xf32>")
            e("        %vb = vector.fptrunc<daz> %vf : vector<64xf32> to vector<64xbf16>")
            e(f"        vector.store %vb, %c_dst_bf16[%q_off] : vector<64xbf16>, view<{out_rec_bf16}xbf16>")
            e("      }")
            e(f"      channel.publish %c_wr : write<tile<{out_rec_i32}xi32>>")
            if is_egress_owner:
                e(f"      %c_rd0, %c_src0 = channel.acquire %c_own : channel<tile<{out_rec_i32}xi32>> -> (read<tile<{out_rec_i32}xi32>>, view<{out_rec_i32}xi32>)")
                e(f"      %c_rd1, %c_src1 = channel.acquire %c_nbr : channel<tile<{out_rec_i32}xi32>> -> (read<tile<{out_rec_i32}xi32>>, view<{out_rec_i32}xi32>)")
                e("      %rel_b = index.mul %rec_idx, %c_rec_bytes : index")
                e("      %byte_b0 = index.add %tile_base, %rel_b : index")
                e("      %off_b0 = index.cast %byte_b0 : index to offset")
                e(f"      %ext_c0 = buffer.view %c_out[%off_b0] : buffer -> view<{out_rec_i32}xi32>")
                e(f"      %cp_c0 = kernel.async.copy %c_src0 to %ext_c0 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_rec_i32}xi32> to view<{out_rec_i32}xi32> -> kernel.async.token")
                e("      %grp_c0 = kernel.async.group %cp_c0 : kernel.async.token -> kernel.async.group")
                e("      kernel.async.wait %grp_c0 {newer_groups = 0} : kernel.async.group")
                e("      %byte_b1 = index.add %nbr_base, %rel_b : index")
                e("      %off_b1 = index.cast %byte_b1 : index to offset")
                e(f"      %ext_c1 = buffer.view %c_out[%off_b1] : buffer -> view<{out_rec_i32}xi32>")
                e(f"      %cp_c1 = kernel.async.copy %c_src1 to %ext_c1 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_rec_i32}xi32> to view<{out_rec_i32}xi32> -> kernel.async.token")
                e("      %grp_c1 = kernel.async.group %cp_c1 : kernel.async.token -> kernel.async.group")
                e("      kernel.async.wait %grp_c1 {newer_groups = 0} : kernel.async.group")
                e(f"      channel.release %c_rd0 : read<tile<{out_rec_i32}xi32>>")
                e(f"      channel.release %c_rd1 : read<tile<{out_rec_i32}xi32>>")
            e("    }")

        e("    scf.yield %wslot_end, %aslot_end : index, index")
        e("  }")
        e("  func.return")
        e("}")
        e("")

    emit_compute(f"{pfx}_tile_egress", True)
    emit_compute(f"{pfx}_tile_helper", False)

    # Per-column pipeline
    a_params = ", ".join(f"%ab{r}: buffer, %a{r}: channel<tile<{a_rec_i32}xi32>>" for r in range(4))
    e(f"pipeline.def<kernel> @{pfx}_col(%col: index) run(%w_buf: buffer, %c_buf: buffer, {a_params}) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e("  %mem_sram = pipeline.memory<workgroup>[%col, 1] : pool")
    e("  %mem_r0 = pipeline.memory<workgroup>[%col, 2] : pool")
    e("  %mem_r1 = pipeline.memory<workgroup>[%col, 3] : pool")
    e("  %mem_r2 = pipeline.memory<workgroup>[%col, 4] : pool")
    e("  %mem_r3 = pipeline.memory<workgroup>[%col, 5] : pool")
    e(f"  %ws_buf, %w_sram = func.call @{pfx}_make_ring_w(%mem_sram, %c2) : (pool, index) -> (buffer, channel<tile<{w_rec_i32}xi32>>)")
    for r in range(4):
        e(f"  %wb_r{r}, %w_r{r} = func.call @{pfx}_make_ring_w(%mem_r{r}, %c2) : (pool, index) -> (buffer, channel<tile<{w_rec_i32}xi32>>)")
    e(f"  %co0_b, %c_own0 = func.call @{pfx}_make_ring_out(%mem_r0, %c1) : (pool, index) -> (buffer, channel<tile<{out_rec_i32}xi32>>)")
    e(f"  %cn0_b, %c_nbr0 = func.call @{pfx}_make_ring_out(%mem_r0, %c1) : (pool, index) -> (buffer, channel<tile<{out_rec_i32}xi32>>)")
    e(f"  %co2_b, %c_own2 = func.call @{pfx}_make_ring_out(%mem_r2, %c1) : (pool, index) -> (buffer, channel<tile<{out_rec_i32}xi32>>)")
    e(f"  %cn2_b, %c_nbr2 = func.call @{pfx}_make_ring_out(%mem_r2, %c1) : (pool, index) -> (buffer, channel<tile<{out_rec_i32}xi32>>)")
    e("  pipeline.strand workers([%col, 2], [1, 1], [1, 1]) {")
    e(f"    func.call @{pfx}_ingress_w(%w_buf, %w_sram, %col) : (buffer, channel<tile<{w_rec_i32}xi32>>, index)")
    e("  }")
    e("  pipeline.strand workers([%col, 2], [1, 1], [1, 1]) {")
    e(f"    func.call @{pfx}_dist4_w(%w_sram, %w_r0, %w_r1, %w_r2, %w_r3) : (channel<tile<{w_rec_i32}xi32>>, channel<tile<{w_rec_i32}xi32>>, channel<tile<{w_rec_i32}xi32>>, channel<tile<{w_rec_i32}xi32>>, channel<tile<{w_rec_i32}xi32>>)")
    e("  }")
    e("  pipeline.strand workers([%col, 2], [1, 1], [1, 1]) {")
    e(f"    func.call @{pfx}_tile_egress(%ab0, %a0, %wb_r0, %w_r0, %c_own0, %c_nbr0, %c_buf, %col, %c0) : (buffer, channel<tile<{a_rec_i32}xi32>>, buffer, channel<tile<{w_rec_i32}xi32>>, channel<tile<{out_rec_i32}xi32>>, channel<tile<{out_rec_i32}xi32>>, buffer, index, index)")
    e("  }")
    e("  pipeline.strand workers([%col, 3], [1, 1], [1, 1]) {")
    e(f"    func.call @{pfx}_tile_helper(%ab1, %a1, %wb_r1, %w_r1, %c_nbr0) : (buffer, channel<tile<{a_rec_i32}xi32>>, buffer, channel<tile<{w_rec_i32}xi32>>, channel<tile<{out_rec_i32}xi32>>)")
    e("  }")
    e("  pipeline.strand workers([%col, 4], [1, 1], [1, 1]) {")
    e(f"    func.call @{pfx}_tile_egress(%ab2, %a2, %wb_r2, %w_r2, %c_own2, %c_nbr2, %c_buf, %col, %c2) : (buffer, channel<tile<{a_rec_i32}xi32>>, buffer, channel<tile<{w_rec_i32}xi32>>, channel<tile<{out_rec_i32}xi32>>, channel<tile<{out_rec_i32}xi32>>, buffer, index, index)")
    e("  }")
    e("  pipeline.strand workers([%col, 5], [1, 1], [1, 1]) {")
    e(f"    func.call @{pfx}_tile_helper(%ab3, %a3, %wb_r3, %w_r3, %c_nbr2) : (buffer, channel<tile<{a_rec_i32}xi32>>, buffer, channel<tile<{w_rec_i32}xi32>>, channel<tile<{out_rec_i32}xi32>>)")
    e("  }")
    e("}")
    e("")

    # Top-level 8-column pipeline
    e(f"pipeline.def<kernel> public retain target(@{arr_target}) @{symbol}() run(%a_arg: buffer, %w_arg: buffer, %c_arg: buffer) {{")
    e("  %a_u, %w_u, %c_u = buffer.assume.noalias %a_arg, %w_arg, %c_arg : buffer, buffer, buffer")
    e("  %a, %w, %c = buffer.assume.alignment %a_u, %w_u, %c_u {minimum_alignment = 64} : buffer, buffer, buffer")
    for i in range(8):
        e(f"  %c{i} = index.constant {i} : index")
    for r in range(4):
        e(f"  %amem{r} = pipeline.memory<workgroup>[{r}, 1] : pool")
        e(f"  %asb{r}, %asrc{r} = func.call @{pfx}_make_ring_a(%amem{r}, %c2) : (pool, index) -> (buffer, channel<tile<{a_rec_i32}xi32>>)")
    a_tys = ", ".join(f"buffer, channel<tile<{a_rec_i32}xi32>>" for _ in range(4))
    for col in range(8):
        for r in range(4):
            e(f"  %m_{col}_{r} = pipeline.memory<workgroup>[{col}, {r+2}] : pool")
            e(f"  %ab_{col}_{r}, %a_{col}_{r} = func.call @{pfx}_make_ring_a(%m_{col}_{r}, %c2) : (pool, index) -> (buffer, channel<tile<{a_rec_i32}xi32>>)")
        a_args = ", ".join(f"%ab_{col}_{r}, %a_{col}_{r}" for r in range(4))
        e(f"  pipeline.compose @{pfx}_col[%c{col}](%w, %c, {a_args}) : [index](buffer, buffer, {a_tys})")
    for r in range(4):
        e(f"  pipeline.strand workers([{r}, 2], [1, 1], [1, 1]) {{")
        e(f"    func.call @{pfx}_ingress_a(%a, %asrc{r}, %c{r}) : (buffer, channel<tile<{a_rec_i32}xi32>>, index)")
        e("  }")
        dlist = ", ".join(f"%a_{col}_{r}" for col in range(8))
        dtys = ", ".join(f"channel<tile<{a_rec_i32}xi32>>" for _ in range(9))
        e(f"  pipeline.strand workers([{r}, 2], [1, 1], [1, 1]) {{")
        e(f"    func.call @{pfx}_dist8_a(%asrc{r}, {dlist}) : ({dtys})")
        e("  }")
    e("}")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate 32-core AIE2P NPU FFN Loom kernels.")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--M", type=int, default=512)
    ap.add_argument("--H", type=int, default=5120)
    ap.add_argument("--I-npu", type=int, default=9216)
    ap.add_argument("--down-c-offset", type=int, default=0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sw = emit_npu_gemm_module(
        symbol=f"npu_ffn_swiglu_{args.M}",
        mode="swiglu",
        M=args.M,
        K=args.H,
        N=args.I_npu,
        tk=128,
        a_strip=32,
    )
    dn = emit_npu_gemm_module(
        symbol=f"npu_ffn_down_{args.M}",
        mode="down",
        M=args.M,
        K=args.I_npu,
        N=args.H,
        tk=128,
        a_strip=32,
        c_byte_offset=args.down_c_offset,
    )
    (args.out_dir / f"npu_ffn_swiglu_{args.M}.loom").write_text(sw)
    (args.out_dir / f"npu_ffn_down_{args.M}.loom").write_text(dn)
    print(f"Generated {args.out_dir}/npu_ffn_swiglu_{args.M}.loom ({len(sw)} B)")
    print(f"Generated {args.out_dir}/npu_ffn_down_{args.M}.loom ({len(dn)} B)")


if __name__ == "__main__":
    main()
