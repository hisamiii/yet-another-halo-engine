#!/usr/bin/env python3
"""Generate 32-core AIE2P NPU FFN Loom kernels (4-M-group x 8-N-slice, TK=256, BF16-C).

Produces two self-contained, zero-host-repack NPU kernels for M=512 tokens across
all 8 columns x 4 compute rows = 32 AIE2P cores on Strix Halo (xdna://0?columns=8):

  1. @npu_ffn_swiglu_512: Fused FFN Gate + Up + SiLU*Up -> BFP16EBS8 H
     Computes H = bfp16(SiLU(A @ W_gate^T) * (A @ W_up^T)) directly into the
     exact 4-M-group N/S-shared MemTile-retained BFP16EBS8 layout consumed by
     @npu_ffn_down_512 (zero GPU repacking between Gate/Up and Down).

  2. @npu_ffn_down_512: Single-dispatch 2-batch FFN Down -> BF16 C_down
     Splits K = I_npu into 2 K-halves (each 100% retained in the 8 MemTiles
     for zero H DRAM re-reads) and writes 2 BF16 partial output halves at
     c_byte_offset for GPU unpack + residual-add.

Architecture (4-M-group x 8-N-slice, tm=128, tn=64, TK=256, BF16-C):
  - 4 M-groups (g=0..3, cols {2g, 2g+1}): each owns 128 tokens = 8 16-row strips.
    MemTile [2g, 1] retains even strips (mp=0,2,4,6); MemTile [2g+1, 1] retains
    odd strips (mp=1,3,5,7). Rows 0,2 receive even A and rows 1,3 receive odd A;
    N/S core pairs (r=0<->1, r=2<->3) share via ns_sync + neighbor SRAM pointer.
  - 8 N-slices (ns = (col%2)*4 + r in 0..7): all 8 Shim columns stream distinct
    weight slices in parallel through 2-slot MemTiles and 4-way multicast across
    the 4 M-groups (r_W = 1, r_A = 1).
  - Disjoint 16 KB core SRAM banks: A2 in Bank 0 (0..9215), C_bf16 (16384 B)
    allocated between A2 and W2, W2 (36864 B) in Banks 1..3 (zero A/W bank
    conflicts during MMA!).
  - Early vlda.fill.512 / vldb.fill.512 refill at s%4==3 hides FIFO refill
    latency across subsequent MMA steps.
  - Down uses zero-copy 16 KB own-C channel DMA + 2048 B peer handoff channel.
"""
from __future__ import annotations

import argparse
import pathlib


def _emit_mma_strip_fn(
    lines: list[str],
    core_sym: str,
    fn_name: str,
    np_cnt: int,
    k_steps: int,
    is_first_kc: bool,
    inline: bool = False,
) -> None:
    """Emit low-IR BF16-C MMA microkernel for one 16x64 strip over TK."""
    e = lines.append
    inl = "inline " if inline else ""
    e(
        f"low.func.def {inl}target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%a_base: reg<aie2p.ep>, %a_off: reg<aie2p.er>, "
        "%w_base: reg<aie2p.ep>, %w_off: reg<aie2p.er>, "
        "%c_base: reg<aie2p.ep>, %c_off: reg<aie2p.er>) asm {"
    )
    e("  %a_mod = mov.modifier %a_off")
    e("  %a_buf = padda.modifier %a_base, %a_mod")
    e("  %w_mod = mov.modifier %w_off")
    e("  %w_buf = padda.modifier %w_base, %w_mod")
    e("  %c_mod = mov.modifier %c_off")
    e("  %c_buf = padda.modifier %c_base, %c_mod")
    e("  %ctrl = mova.i32 780")
    e("  set.rounding 12")
    e("  %m128 = mova.modifier 128")
    if not is_first_kc:
        e("  %c_ld = copy %c_buf : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_st = copy %c_buf : reg<aie2p.ep> -> reg<aie2p.ep>")
    cur_ld = "%c_ld"
    cur_st = "%c_st"

    def emit_ld(tag: str) -> str:
        nonlocal cur_ld
        e(f"  %{tag}_h0 = vlda.convert.bf16x32.to.f32x32 {cur_ld}, 0")
        e(f"  %{tag}_h1 = vlda.convert.bf16x32.to.f32x32 {cur_ld}, 64")
        e(
            f"  %{tag} = concat(%{tag}_h0, %{tag}_h1) : "
            "(reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>"
        )
        nxt = f"%cld_{tag}"
        e(f"  {nxt} = padda.modifier {cur_ld}, %m128")
        cur_ld = nxt
        return f"%{tag}"

    def emit_st(tag: str, val: str) -> None:
        nonlocal cur_st
        e(f"  %{tag}_s0 = slice {val}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  vst.convert.f32x32.to.bf16x32 %{tag}_s0, {cur_st}, 0")
        e(f"  %{tag}_s1 = slice {val}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  vst.convert.f32x32.to.bf16x32 %{tag}_s1, {cur_st}, 64")
        nxt = f"%cst_{tag}"
        e(f"  {nxt} = padda.modifier {cur_st}, %m128")
        cur_st = nxt

    e("  %wp0_i = mov.load-fifo.pointer %w_buf")
    e("  %wpos0_i = mova.fifo.position 0")
    e("  %wp_init, %wf_init, %wpos_init = vldb.fill.512.empty %wp0_i, %wpos0_i")
    cur_wp, cur_wf, cur_wpos = "%wp_init", "%wf_init", "%wpos_init"
    cur_ap = cur_af = cur_apos = ""

    def start_a(tag: str) -> None:
        nonlocal cur_ap, cur_af, cur_apos
        e(f"  %ap_{tag}_i = mov.load-fifo.pointer %a_buf")
        e(f"  %apos_{tag}_i = mova.fifo.position 0")
        e(f"  %ap_{tag}, %af_{tag}, %apos_{tag} = vlda.fill.512.empty %ap_{tag}_i, %apos_{tag}_i")
        cur_ap, cur_af, cur_apos = f"%ap_{tag}", f"%af_{tag}", f"%apos_{tag}"

    start_a("t0")
    total_steps = np_cnt * k_steps

    def pop_one(step_idx: int) -> tuple[str, str, str, str]:
        nonlocal cur_ap, cur_af, cur_apos, cur_wp, cur_wf, cur_wpos
        ti, s = divmod(step_idx, k_steps)
        tag = f"p{ti}_{s}"
        aop = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
        wop = "vldb.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %a0_{tag}, %ap0_{tag}, %af0_{tag}, %apos0_{tag} = {aop} {cur_ap}, {cur_af}, {cur_apos}")
        e(f"  %w0_{tag}, %wp0_{tag}, %wf0_{tag}, %wpos0_{tag} = {wop} {cur_wp}, {cur_wf}, {cur_wpos}")
        e(f"  %a1_{tag}, %ap1_{tag}, %af1_{tag}, %apos1_{tag} = vlda.pop.bfp16ebs8 %ap0_{tag}, %af0_{tag}, %apos0_{tag}")
        e(f"  %w1_{tag}, %wp1_{tag}, %wf1_{tag}, %wpos1_{tag} = vldb.pop.bfp16ebs8 %wp0_{tag}, %wf0_{tag}, %wpos0_{tag}")
        cur_ap, cur_af, cur_apos = f"%ap1_{tag}", f"%af1_{tag}", f"%apos1_{tag}"
        cur_wp, cur_wf, cur_wpos = f"%wp1_{tag}", f"%wf1_{tag}", f"%wpos1_{tag}"
        # Every 4 k-steps (= 8 pops = 576 B = 9 x 64 B), the 64B load FIFO drains
        # completely. Refill immediately after s%4==3 so fill latency overlaps the
        # next k-step's MMAs before pop.buffered64 consumes it.
        if s % 4 == 3 and step_idx + 1 < total_steps:
            if s == k_steps - 1:
                start_a(f"t{ti + 1}")
            else:
                e(f"  %eafp_{tag}, %eaff_{tag}, %eafpos_{tag} = vlda.fill.512 {cur_ap}, {cur_af}, {cur_apos}")
                cur_ap, cur_af, cur_apos = f"%eafp_{tag}", f"%eaff_{tag}", f"%eafpos_{tag}"
            e(f"  %ewfp_{tag}, %ewff_{tag}, %ewfpos_{tag} = vldb.fill.512 {cur_wp}, {cur_wf}, {cur_wpos}")
            cur_wp, cur_wf, cur_wpos = f"%ewfp_{tag}", f"%ewff_{tag}", f"%ewfpos_{tag}"
        return f"%a0_{tag}", f"%a1_{tag}", f"%w0_{tag}", f"%w1_{tag}"

    c_cur = None if is_first_kc else [emit_ld(f"t0_c{i}") for i in range(4)]
    buf = {0: pop_one(0), 1: pop_one(1)}
    prev_c11 = None
    prev_tag = None

    for step in range(total_steps):
        ti, s = divmod(step, k_steps)
        if step + 2 < total_steps:
            buf[step + 2] = pop_one(step + 2)
        a0, a1, w0, w1 = buf.pop(step)
        st = f"t{ti}_s{s}"

        if prev_c11 is not None and s < 2:
            e(f"  %{prev_tag}_s{s} = slice {prev_c11}[{s * 2}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  vst.convert.f32x32.to.bf16x32 %{prev_tag}_s{s}, {cur_st}, {s * 64}")
            if s == 1:
                nxt = f"%cst_{prev_tag}"
                e(f"  {nxt} = padda.modifier {cur_st}, %m128")
                cur_st = nxt
                prev_c11 = None

        if (not is_first_kc) and ti + 1 < np_cnt and (k_steps - 3 <= s <= k_steps - 2):
            q = s - (k_steps - 3)
            e(f"  %nt{ti + 1}_c0_h{q} = vlda.convert.bf16x32.to.f32x32 {cur_ld}, {q * 64}")
            if q == 1:
                e(
                    f"  %nt{ti + 1}_c0 = concat(%nt{ti + 1}_c0_h0, %nt{ti + 1}_c0_h1) : "
                    "(reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>"
                )
                nxt = f"%cld_nt{ti + 1}_c0"
                e(f"  {nxt} = padda.modifier {cur_ld}, %m128")
                cur_ld = nxt

        if is_first_kc and s == 0:
            e(f"  %c00_{st} = mmul.bfp16ebs8.m8n8k8 {a0}, {w0}, %ctrl")
            e(f"  %c01_{st} = mmul.bfp16ebs8.m8n8k8 {a0}, {w1}, %ctrl")
            e(f"  %c10_{st} = mmul.bfp16ebs8.m8n8k8 {a1}, {w0}, %ctrl")
            e(f"  %c11_{st} = mmul.bfp16ebs8.m8n8k8 {a1}, {w1}, %ctrl")
        else:
            assert c_cur is not None
            c00, c01, c10, c11 = c_cur
            e(f"  %c00_{st} = mma.bfp16ebs8.m8n8k8 {c00}, {a0}, {w0}, %ctrl")
            e(f"  %c01_{st} = mma.bfp16ebs8.m8n8k8 {c01}, {a0}, {w1}, %ctrl")
            e(f"  %c10_{st} = mma.bfp16ebs8.m8n8k8 {c10}, {a1}, {w0}, %ctrl")
            e(f"  %c11_{st} = mma.bfp16ebs8.m8n8k8 {c11}, {a1}, {w1}, %ctrl")
        c_cur = [f"%c00_{st}", f"%c01_{st}", f"%c10_{st}", f"%c11_{st}"]

        if s == k_steps - 1:
            if ti + 1 < np_cnt:
                if is_first_kc:
                    emit_st(f"t{ti}_c0", c_cur[0])
                    emit_st(f"t{ti}_c1", c_cur[1])
                    emit_st(f"t{ti}_c2", c_cur[2])
                    prev_c11 = c_cur[3]
                    prev_tag = f"t{ti}_c3"
                    c_cur = None
                else:
                    emit_st(f"t{ti}_c0", c_cur[0])
                    nc1 = emit_ld(f"t{ti + 1}_c1")
                    emit_st(f"t{ti}_c1", c_cur[1])
                    nc2 = emit_ld(f"t{ti + 1}_c2")
                    emit_st(f"t{ti}_c2", c_cur[2])
                    nc3 = emit_ld(f"t{ti + 1}_c3")
                    prev_c11 = c_cur[3]
                    prev_tag = f"t{ti}_c3"
                    c_cur = [f"%nt{ti + 1}_c0", nc1, nc2, nc3]
            else:
                for i in range(4):
                    emit_st(f"t{ti}_c{i}", c_cur[i])

    e("  return")
    e("}")
    e("")


def _emit_mma_2row_zacc_fn(
    lines: list[str],
    core_sym: str,
    fn_name: str,
    np_cnt: int,
    k_steps: int,
    inline: bool = True,
) -> None:
    """Emit fused 2-row BF16-C MMA strip ([A_own, A_nbr]) with hardware zero-acc (ctrl=780+zflag)."""
    e = lines.append
    inl = "inline " if inline else ""
    np_total = 2 * np_cnt
    e(
        f"low.func.def {inl}target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%ao_base: reg<aie2p.ep>, %an_base: reg<aie2p.ep>, %a_off: reg<aie2p.er>, "
        "%w_base: reg<aie2p.ep>, %w_off: reg<aie2p.er>, "
        "%c_base: reg<aie2p.ep>, %co_off: reg<aie2p.er>, %cn_off: reg<aie2p.er>, "
        "%zflag: reg<aie2p.er>) asm {"
    )
    e("  %a_mod = mov.modifier %a_off")
    e("  %a_mod2 = copy %a_mod : reg<aie2p.em> -> reg<aie2p.em>")
    e("  %ao_buf = padda.modifier %ao_base, %a_mod")
    e("  %an_buf = padda.modifier %an_base, %a_mod2")
    e("  %w_mod = mov.modifier %w_off")
    e("  %w_buf = padda.modifier %w_base, %w_mod")
    e("  %co_mod = mov.modifier %co_off")
    e("  %c_base2 = copy %c_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %co_buf = padda.modifier %c_base, %co_mod")
    e("  %cn_mod = mov.modifier %cn_off")
    e("  %cn_buf = padda.modifier %c_base2, %cn_mod")
    e("  %ctrl = mova.i32 780")
    e("  %ctrl0 = add.rr %ctrl, %zflag")
    e("  %m128 = mova.modifier 128")
    e("  %c_ld = copy %co_buf : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_st = copy %co_buf : reg<aie2p.ep> -> reg<aie2p.ep>")
    cur_ld = "%c_ld"
    cur_st = "%c_st"

    def switch_ld(tag: str) -> None:
        nonlocal cur_ld
        e(f"  %cld_sw_{tag} = copy %cn_buf : reg<aie2p.ep> -> reg<aie2p.ep>")
        cur_ld = f"%cld_sw_{tag}"

    def switch_st(tag: str) -> None:
        nonlocal cur_st
        e(f"  %cst_sw_{tag} = copy %cn_buf : reg<aie2p.ep> -> reg<aie2p.ep>")
        cur_st = f"%cst_sw_{tag}"

    def emit_ld(tag: str) -> str:
        nonlocal cur_ld
        e(f"  %{tag}_h0 = vlda.convert.bf16x32.to.f32x32 {cur_ld}, 0")
        e(f"  %{tag}_h1 = vlda.convert.bf16x32.to.f32x32 {cur_ld}, 64")
        e(
            f"  %{tag} = concat(%{tag}_h0, %{tag}_h1) : "
            "(reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>"
        )
        nxt = f"%cld_{tag}"
        e(f"  {nxt} = padda.modifier {cur_ld}, %m128")
        cur_ld = nxt
        return f"%{tag}"

    def emit_st(tag: str, val: str) -> None:
        nonlocal cur_st
        e(f"  %{tag}_s0 = slice {val}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  vst.convert.f32x32.to.bf16x32 %{tag}_s0, {cur_st}, 0")
        e(f"  %{tag}_s1 = slice {val}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e(f"  vst.convert.f32x32.to.bf16x32 %{tag}_s1, {cur_st}, 64")
        nxt = f"%cst_{tag}"
        e(f"  {nxt} = padda.modifier {cur_st}, %m128")
        cur_st = nxt

    cur_wp = cur_wf = cur_wpos = ""
    cur_ap = cur_af = cur_apos = ""

    def start_w(tag: str) -> None:
        nonlocal cur_wp, cur_wf, cur_wpos
        e(f"  %wp_{tag}_i = mov.load-fifo.pointer %w_buf")
        e(f"  %wpos_{tag}_i = mova.fifo.position 0")
        e(f"  %wp_{tag}, %wf_{tag}, %wpos_{tag} = vldb.fill.512.empty %wp_{tag}_i, %wpos_{tag}_i")
        cur_wp, cur_wf, cur_wpos = f"%wp_{tag}", f"%wf_{tag}", f"%wpos_{tag}"

    def start_a(a_reg: str, tag: str) -> None:
        nonlocal cur_ap, cur_af, cur_apos
        e(f"  %ap_{tag}_i = mov.load-fifo.pointer {a_reg}")
        e(f"  %apos_{tag}_i = mova.fifo.position 0")
        e(f"  %ap_{tag}, %af_{tag}, %apos_{tag} = vlda.fill.512.empty %ap_{tag}_i, %apos_{tag}_i")
        cur_ap, cur_af, cur_apos = f"%ap_{tag}", f"%af_{tag}", f"%apos_{tag}"

    start_w("r0")
    start_a("%ao_buf", "t0")
    total_steps = np_total * k_steps

    def pop_one(step_idx: int) -> tuple[str, str, str, str]:
        nonlocal cur_ap, cur_af, cur_apos, cur_wp, cur_wf, cur_wpos
        ti, s = divmod(step_idx, k_steps)
        tag = f"p{ti}_{s}"
        aop = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
        wop = "vldb.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %a0_{tag}, %ap0_{tag}, %af0_{tag}, %apos0_{tag} = {aop} {cur_ap}, {cur_af}, {cur_apos}")
        e(f"  %w0_{tag}, %wp0_{tag}, %wf0_{tag}, %wpos0_{tag} = {wop} {cur_wp}, {cur_wf}, {cur_wpos}")
        e(f"  %a1_{tag}, %ap1_{tag}, %af1_{tag}, %apos1_{tag} = vlda.pop.bfp16ebs8 %ap0_{tag}, %af0_{tag}, %apos0_{tag}")
        e(f"  %w1_{tag}, %wp1_{tag}, %wf1_{tag}, %wpos1_{tag} = vldb.pop.bfp16ebs8 %wp0_{tag}, %wf0_{tag}, %wpos0_{tag}")
        cur_ap, cur_af, cur_apos = f"%ap1_{tag}", f"%af1_{tag}", f"%apos1_{tag}"
        cur_wp, cur_wf, cur_wpos = f"%wp1_{tag}", f"%wf1_{tag}", f"%wpos1_{tag}"
        if s % 4 == 3 and step_idx + 1 < total_steps:
            if s == k_steps - 1:
                nxt_a = "%an_buf" if (ti + 1 >= np_cnt) else "%ao_buf"
                start_a(nxt_a, f"t{ti + 1}")
                if ti + 1 == np_cnt:
                    start_w("r1")
                else:
                    e(f"  %ewfp_{tag}, %ewff_{tag}, %ewfpos_{tag} = vldb.fill.512 {cur_wp}, {cur_wf}, {cur_wpos}")
                    cur_wp, cur_wf, cur_wpos = f"%ewfp_{tag}", f"%ewff_{tag}", f"%ewfpos_{tag}"
            else:
                e(f"  %eafp_{tag}, %eaff_{tag}, %eafpos_{tag} = vlda.fill.512 {cur_ap}, {cur_af}, {cur_apos}")
                cur_ap, cur_af, cur_apos = f"%eafp_{tag}", f"%eaff_{tag}", f"%eafpos_{tag}"
                e(f"  %ewfp_{tag}, %ewff_{tag}, %ewfpos_{tag} = vldb.fill.512 {cur_wp}, {cur_wf}, {cur_wpos}")
                cur_wp, cur_wf, cur_wpos = f"%ewfp_{tag}", f"%ewff_{tag}", f"%ewfpos_{tag}"
        return f"%a0_{tag}", f"%a1_{tag}", f"%w0_{tag}", f"%w1_{tag}"

    c_cur = [emit_ld(f"t0_c{i}") for i in range(4)]
    buf = {0: pop_one(0), 1: pop_one(1), 2: pop_one(2)}
    prev_c11 = None
    prev_tag = None
    prev_sw_st = False

    for step in range(total_steps):
        ti, s = divmod(step, k_steps)
        if step + 3 < total_steps:
            buf[step + 3] = pop_one(step + 3)
        a0, a1, w0, w1 = buf.pop(step)
        st = f"t{ti}_s{s}"

        if prev_c11 is not None and s < 2:
            e(f"  %{prev_tag}_s{s} = slice {prev_c11}[{s * 2}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  vst.convert.f32x32.to.bf16x32 %{prev_tag}_s{s}, {cur_st}, {s * 64}")
            if s == 1:
                if prev_sw_st:
                    switch_st(prev_tag)
                    prev_sw_st = False
                else:
                    nxt = f"%cst_{prev_tag}"
                    e(f"  {nxt} = padda.modifier {cur_st}, %m128")
                    cur_st = nxt
                prev_c11 = None

        if ti + 1 < np_total and (k_steps - 3 <= s <= k_steps - 2):
            if ti + 1 == np_cnt and s == k_steps - 3:
                switch_ld(f"t{ti + 1}")
            q = s - (k_steps - 3)
            e(f"  %nt{ti + 1}_c0_h{q} = vlda.convert.bf16x32.to.f32x32 {cur_ld}, {q * 64}")
            if q == 1:
                e(
                    f"  %nt{ti + 1}_c0 = concat(%nt{ti + 1}_c0_h0, %nt{ti + 1}_c0_h1) : "
                    "(reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>"
                )
                nxt = f"%cld_nt{ti + 1}_c0"
                e(f"  {nxt} = padda.modifier {cur_ld}, %m128")
                cur_ld = nxt

        c00, c01, c10, c11 = c_cur
        cf = "%ctrl0" if s == 0 else "%ctrl"
        e(f"  %c00_{st} = mma.bfp16ebs8.m8n8k8 {c00}, {a0}, {w0}, {cf}")
        e(f"  %c01_{st} = mma.bfp16ebs8.m8n8k8 {c01}, {a0}, {w1}, {cf}")
        e(f"  %c10_{st} = mma.bfp16ebs8.m8n8k8 {c10}, {a1}, {w0}, {cf}")
        e(f"  %c11_{st} = mma.bfp16ebs8.m8n8k8 {c11}, {a1}, {w1}, {cf}")
        c_cur = [f"%c00_{st}", f"%c01_{st}", f"%c10_{st}", f"%c11_{st}"]

        if s == k_steps - 1:
            if ti + 1 < np_total:
                emit_st(f"t{ti}_c0", c_cur[0])
                nc1 = emit_ld(f"t{ti + 1}_c1")
                emit_st(f"t{ti}_c1", c_cur[1])
                nc2 = emit_ld(f"t{ti + 1}_c2")
                emit_st(f"t{ti}_c2", c_cur[2])
                nc3 = emit_ld(f"t{ti + 1}_c3")
                prev_c11 = c_cur[3]
                prev_tag = f"t{ti}_c3"
                prev_sw_st = (ti + 1 == np_cnt)
                c_cur = [f"%nt{ti + 1}_c0", nc1, nc2, nc3]
            else:
                for i in range(4):
                    emit_st(f"t{ti}_c{i}", c_cur[i])

    e("  return")
    e("}")
    e("")


def emit_npu_sw2_module(
    symbol: str,
    mode: str,
    M: int = 512,
    K: int = 5120,
    N: int = 8704,
    tk: int = 256,
    c_byte_offset: int = 0,
    m_batches: int = 1,
    a_m_batches: int | None = None,
    a_batch_offset: int = 0,
    h_m_batches: int | None = None,
    h_batch_offset: int = 0,
    c_m_batches: int | None = None,
    c_batch_offset: int = 0,
    tm_c: int | None = None,
    tn_c: int | None = None,
    n_batches: int | None = None,
    h_tk512: bool = True,
) -> str:
    """Emit a 32-core S_W=2 (8-M-group x 4-N-slice, TK=256 or TK=512) AIE2P kernel with
    ERT CONFIGURATION async egress for swiglu, down, and proj.
    """
    assert mode in ("swiglu", "down", "proj"), f"unsupported S_W=2 mode: {mode}"
    if tm_c is None:
        tm_c = 64 if (tk == 512 or mode != "proj") else 128
    if tn_c is None:
        tn_c = 64 if (tk == 512 or mode == "proj") else 128
    assert M == 8 * tm_c * m_batches and tk in (256, 512) and c_byte_offset % 64 == 0
    if a_m_batches is None:
        a_m_batches = m_batches
    if h_m_batches is None:
        h_m_batches = m_batches
    if c_m_batches is None:
        c_m_batches = m_batches

    n_mp = tm_c // 16
    half_tn = tn_c // 2
    half_np = half_tn // 16
    k_steps = tk // 8

    if mode == "swiglu":
        assert K % tk == 0 and N % (4 * half_tn) == 0
        n_batches = 1
        n_panels = N // (4 * half_tn)
        if h_tk512:
            assert n_panels % 2 == 0, f"h_tk512 requires even n_panels, got {n_panels}"
        n_kc = K // tk
        out_strip_bytes = 16 * half_tn * 9 // 8  # 1152 B
        out_strip_i32 = out_strip_bytes // 4     # 288
        out_chunk_bytes = out_strip_bytes        # 1152 B per strip (2 ping-pong slots = 2304 B, per-core direct egress!)
        out_chunk_i32 = out_strip_i32            # 288
    else:
        if n_batches is None:
            n_batches = 1 if (mode == "proj" and tk == 512) else 2
        assert K % (n_batches * tk) == 0 and N % (4 * tn_c) == 0
        n_panels = N // (4 * tn_c)
        n_kc = (K // n_batches) // tk
        out_strip_bytes = 0
        out_strip_i32 = 0
        out_chunk_bytes = tm_c * tn_c * 2        # 8192 B (64x64) or 16384 B (128x64/64x128)
        out_chunk_i32 = out_chunk_bytes // 4     # 2048 or 4096

    total_a_batches = m_batches * n_batches
    total_panels = total_a_batches * n_panels
    a_rec_bytes = 16 * tk * 9 // 8       # 4608 B
    a_rec_i32 = a_rec_bytes // 4         # 1152
    w_rec_bytes = half_tn * tk * 9 // 8  # 18432 B
    w_rec_i32 = w_rec_bytes // 4         # 4608
    c_tile_bytes = tm_c * tn_c * 2       # 16384 B
    c_tile_i32 = c_tile_bytes // 4       # 4096
    c_strip_bf16 = 16 * tn_c             # 2048 bf16
    c_strip_bytes = c_strip_bf16 * 2     # 4096 B
    c_half_strip_bytes = c_strip_bytes // 2  # 2048 B
    c_total_bf16 = tm_c * tn_c           # 8192 bf16

    a_mt_recs = n_kc * n_mp
    a_mt_bytes = a_mt_recs * a_rec_bytes
    assert a_mt_bytes + 2 * w_rec_bytes + 4 * out_chunk_bytes <= 512 * 1024
    w_recs_per_half = n_batches * n_panels * n_kc
    w_total_recs = m_batches * w_recs_per_half

    pfx = symbol
    arr_sym = f"{pfx}_array"
    core_sym = f"{pfx}_core"
    ta = f"tile<{a_rec_i32}xi32>"
    tw = f"tile<{w_rec_i32}xi32>"
    to = f"tile<{out_chunk_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"aie2p.target<array> @{arr_sym}")
    e(f"aie2p.target<core> @{core_sym}")
    e("")

    _emit_mma_strip_fn(L, core_sym, f"{pfx}_mma1_first", 1, k_steps, is_first_kc=True, inline=True)
    if n_kc > 1:
        _emit_mma_strip_fn(L, core_sym, f"{pfx}_mma1_acc", 1, k_steps, is_first_kc=False, inline=True)

    if mode == "swiglu":
        e(
            f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @{pfx}_vmul_bf16x64_f32("
            "%a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {"
        )
        e("  %ctrl = mova.i32 60")
        e("  %a_lo = slice %a[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e("  %b_lo = slice %b[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e("  %p_lo4 = vmul.bf16x32 %a_lo, %b_lo, %ctrl")
        e("  %r_lo = slice %p_lo4[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e("  %a_hi = slice %a[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e("  %b_hi = slice %b[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e("  %p_hi4 = vmul.bf16x32 %a_hi, %b_hi, %ctrl")
        e("  %r_hi = slice %p_hi4[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e("  %r = concat(%r_lo, %r_hi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        e("  return %r")
        e("}")
        e("")

        e(
            f"func.def @{pfx}_emit_swiglu_strip("
            f"%c_bf16: view<{c_total_bf16}xbf16>, %m_base: index, %dst_i32: view<{out_strip_i32}xi32>) {{"
        )
        e("  %half_b = vector.splatf 0.5 : vector<64xbf16>")
        e("  %one_v = vector.splatf 1.0 : vector<64xf32>")
        e(
            "  %schema = encoding.define #encoding.operand<element_format=bfp16ebs8, "
            "payload_elements=64, payload_packing=target_fragment, payload_registers=18, "
            "rounding=flush_subnormal> : encoding<schema>"
        )
        e(f"  %dst_i8 = view.bitcast %dst_i32 : view<{out_strip_i32}xi32> -> view<{out_strip_bytes}xi8>")
        e("  %c0 = index.constant 0 : index")
        e("  %c1 = index.constant 1 : index")
        e("  %c2 = index.constant 2 : index")
        e("  %c16 = index.constant 16 : index")
        e("  %c64 = index.constant 64 : index")
        e("  %c72 = index.constant 72 : index")
        e("  %c128 = index.constant 128 : index")
        e("  %c256 = index.constant 256 : index")
        e("  %c1024 = index.constant 1024 : index")
        e("  scf.for %bl = [%c0 to %c16 step %c1] {")
        e("    %ki = index.div %bl, %c2 : index")
        e("    %half = index.rem %bl, %c2 : index")
        e("    %np_loc = index.div %ki, %c2 : index")
        e("    %hn = index.rem %ki, %c2 : index")
        e("    %o0 = index.mul %np_loc, %c256 : index")
        e("    %o1 = index.madd %half, %c128, %o0 : index")
        e("    %bo = index.madd %hn, %c64, %o1 : index")
        e("    %gi = index.add %m_base, %bo : index")
        e("    %ui = index.add %gi, %c1024 : index")
        e(f"    %vg = vector.load %c_bf16[%gi] : view<{c_total_bf16}xbf16> -> vector<64xbf16>")
        e(f"    %vu = vector.load %c_bf16[%ui] : view<{c_total_bf16}xbf16> -> vector<64xbf16>")
        e(f"    %hg = low.invoke @{pfx}_vmul_bf16x64_f32(%vg, %half_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %th = vector.tanhf<afn> %hg : vector<64xf32>")
        e("    %s0 = vector.addf %th, %one_v : vector<64xf32>")
        e("    %hg_b = vector.fptrunc<daz> %hg : vector<64xf32> to vector<64xbf16>")
        e("    %s0_b = vector.fptrunc<daz> %s0 : vector<64xf32> to vector<64xbf16>")
        e(f"    %s1 = low.invoke @{pfx}_vmul_bf16x64_f32(%hg_b, %s0_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %s1_b = vector.fptrunc<daz> %s1 : vector<64xf32> to vector<64xbf16>")
        e(f"    %vh = low.invoke @{pfx}_vmul_bf16x64_f32(%s1_b, %vu) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %enc = vector.encode %vh using %schema : vector<64xf32>, encoding<schema> -> vector<72xi8>")
        e("    %do = index.mul %bl, %c72 : index")
        e(f"    vector.store %enc, %dst_i8[%do] : vector<72xi8>, view<{out_strip_bytes}xi8>")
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

    e(f"func.def inline @{pfx}_a_ingress(%input: buffer, %base_off: offset, %mt_ch: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %total = index.constant {total_a_batches * a_mt_recs} : index")
    e(f"  %rec_b = index.constant {a_rec_bytes} : offset")
    e("  scf.for %rec = [%c0 to %total step %c1] {")
    e("    %rel = index.scale %rec, %rec_b : index, offset -> offset")
    e("    %off = index.add %base_off, %rel : offset")
    e(f"    %ext = buffer.view %input[%off] : buffer -> view<{a_rec_i32}xi32>")
    e(f"    %wr, %dst = channel.reserve %mt_ch : channel<{ta}> -> (write<{ta}>, view<{a_rec_i32}xi32>)")
    e(
        f"    %cp = kernel.async.copy %ext to %dst {{cache_scope = workgroup, "
        f"cache_temporal = regular, direction = global_to_workgroup}} : "
        f"view<{a_rec_i32}xi32> to view<{a_rec_i32}xi32> -> kernel.async.token"
    )
    e("    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %grp {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %wr : write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"func.def inline @{pfx}_a_fwd4(%cur: read<{ta}>, "
        f"%d0: channel<{ta}>, %d1: channel<{ta}>, %d2: channel<{ta}>, %d3: channel<{ta}>) -> (read<{ta}>) {{"
    )
    e(
        f"  %keep, %r0, %r1, %r2, %r3 = channel.fanout %cur : read<{ta}> -> "
        f"(read<{ta}>, read<{ta}>, read<{ta}>, read<{ta}>, read<{ta}>)"
    )
    for i in range(4):
        e(f"  %w{i}, %p{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{a_rec_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e(f"  func.return %keep : read<{ta}>")
    e("}")
    e("")

    e(
        f"func.def inline @{pfx}_a_replay(%src: channel<{ta}>, "
        f"%d0: channel<{ta}>, %d1: channel<{ta}>, %d2: channel<{ta}>, %d3: channel<{ta}>) {{"
    )
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %reps = index.constant {n_panels} : index")
    e(f"  %nb = index.constant {total_a_batches} : index")
    e("  scf.for %b = [%c0 to %nb step %c1] {")
    for i in range(a_mt_recs):
        e(f"    %rd_{i}, %pay_{i} = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{a_rec_i32}xi32>)")
    ret_in = ", ".join(f"%k_{i} = %rd_{i} : read<{ta}>" for i in range(a_mt_recs))
    ret_ty = ", ".join(f"read<{ta}>" for _ in range(a_mt_recs))
    ret_out = ", ".join(f"%e_{i}" for i in range(a_mt_recs))
    e(f"    {ret_out} = scf.for %rep = [%c0 to %reps step %c1]({ret_in}) -> ({ret_ty}) {{")
    for i in range(a_mt_recs):
        e(
            f"      %n_{i} = func.call @{pfx}_a_fwd4(%k_{i}, %d0, %d1, %d2, %d3) : "
            f"(read<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>) -> (read<{ta}>)"
        )
    e(f"      scf.yield {', '.join(f'%n_{i}' for i in range(a_mt_recs))} : {ret_ty}")
    e("    }")
    for i in range(a_mt_recs):
        e(f"    channel.release %e_{i} : read<{ta}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @{pfx}_w_ingress(%input: buffer, %base_off: offset, %mt_ch: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %total = index.constant {w_total_recs} : index")
    if m_batches > 1:
        e(f"  %period = index.constant {w_recs_per_half} : index")
        e(f"  %rec_b = index.constant {w_rec_bytes} : index")
    else:
        e(f"  %rec_b = index.constant {w_rec_bytes} : offset")
    e("  scf.for %rec = [%c0 to %total step %c1] {")
    if m_batches > 1:
        e("    %w_idx = index.rem %rec, %period : index")
        e("    %rel_i = index.mul %w_idx, %rec_b : index")
        e("    %rel = index.cast %rel_i : index to offset")
    else:
        e("    %rel = index.scale %rec, %rec_b : index, offset -> offset")
    e("    %off = index.add %base_off, %rel : offset")
    e(f"    %ext = buffer.view %input[%off] : buffer -> view<{w_rec_i32}xi32>")
    e(f"    %wr, %dst = channel.reserve %mt_ch : channel<{tw}> -> (write<{tw}>, view<{w_rec_i32}xi32>)")
    e(
        f"    %cp = kernel.async.copy %ext to %dst {{cache_scope = workgroup, "
        f"cache_temporal = regular, direction = global_to_workgroup}} : "
        f"view<{w_rec_i32}xi32> to view<{w_rec_i32}xi32> -> kernel.async.token"
    )
    e("    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %grp {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %wr : write<{tw}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"func.def inline @{pfx}_w_dist4(%src: channel<{tw}>, "
        f"%d0: channel<{tw}>, %d1: channel<{tw}>, %d2: channel<{tw}>, %d3: channel<{tw}>) {{"
    )
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %total = index.constant {w_total_recs} : index")
    e("  scf.for %rec = [%c0 to %total step %c1] {")
    e(f"    %rd, %pay = channel.acquire %src : channel<{tw}> -> (read<{tw}>, view<{w_rec_i32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %rd : read<{tw}> -> (read<{tw}>, read<{tw}>, read<{tw}>, read<{tw}>)")
    for i in range(4):
        e(f"    %w{i}, %p{i} = channel.reserve %d{i} : channel<{tw}> -> (write<{tw}>, view<{w_rec_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tw}>, write<{tw}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    if mode != "swiglu":
        tot_out_chunks = total_panels
        e(f"func.def inline @{pfx}_out_fwd1(%src: channel<{to}>, %dst: channel<{to}>) {{")
        e("  %c0 = index.constant 0 : index")
        e("  %c1 = index.constant 1 : index")
        e(f"  %total = index.constant {tot_out_chunks} : index")
        e("  scf.for %p = [%c0 to %total step %c1] {")
        e(f"    %rd, %sp = channel.acquire %src : channel<{to}> -> (read<{to}>, view<{out_chunk_i32}xi32>)")
        e(f"    %wr, %dp = channel.reserve %dst : channel<{to}> -> (write<{to}>, view<{out_chunk_i32}xi32>)")
        e(f"    channel.copy %rd -> %wr : read<{to}>, write<{to}>")
        e("  }")
        e("  func.return")
        e("}")
        e("")

        ch_params = ", ".join(f"%mc_{col}_{r}: channel<{to}>" for col in range(8) for r in range(4))
        e(f"func.def inline @{pfx}_ert_egress(%o_dram: buffer, {ch_params}) {{")
        row_groups = ((0, 2), (1, 3))
        for pan in range(total_panels):
            for gi, rows in enumerate(row_groups):
                cps = []
                rds = []
                for col in range(8):
                    for r in rows:
                        off_val = (
                            c_byte_offset
                            + (((col * 4 + r) * c_m_batches + c_batch_offset) * n_batches * n_panels + pan)
                            * out_chunk_bytes
                        )
                        tag = f"p{pan}_g{gi}_{col}_{r}"
                        e(f"  %o_{tag} = index.constant {off_val} : offset")
                        e(f"  %rd_{tag}, %sp_{tag} = channel.acquire %mc_{col}_{r} : channel<{to}> -> (read<{to}>, view<{out_chunk_i32}xi32>)")
                        e(f"  %dv_{tag} = buffer.view %o_dram[%o_{tag}] : buffer -> view<{out_chunk_i32}xi32>")
                        e(
                            f"  %cp_{tag} = kernel.async.copy %sp_{tag} to %dv_{tag} "
                            f"{{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : "
                            f"view<{out_chunk_i32}xi32> to view<{out_chunk_i32}xi32> -> kernel.async.token"
                        )
                        cps.append(f"%cp_{tag}")
                        rds.append(f"%rd_{tag}")
                e(f"  %gp_{pan}_{gi} = kernel.async.group {', '.join(cps)} : {', '.join(['kernel.async.token'] * len(cps))} -> kernel.async.group")
                e(f"  kernel.async.wait %gp_{pan}_{gi} {{newer_groups = 0}} : kernel.async.group")
                for rd in rds:
                    e(f"  channel.release {rd} : read<{to}>")
        e("  func.return")
        e("}")
        e("")

    def emit_sw2_worker(fn_name: str, is_owner: bool = False) -> None:
        out_sig = f"%oc: channel<{to}>"
        if mode == "swiglu":
            extra = (
                f", %o_nbr: channel<{to}>, %o_dram: buffer, %h_base: offset"
                if is_owner
                else ""
            )
        else:
            extra = ""
        e(
            f"func.def inline @{fn_name}(%a_ch: channel<{ta}>, %a_buf: buffer, "
            f"%w_own_ch: channel<{tw}>, %w_own_buf: buffer, %w_nbr_buf: buffer, "
            f"%ns_tx: channel<tile<1xi32>>, %ns_rx: channel<tile<1xi32>>, "
            f"%w_par: index, %c_buf: buffer, {out_sig}{extra}) {{"
        )
        e("  %orig = index.constant 0 : offset")
        e("  %c0 = index.constant 0 : index")
        e("  %c1 = index.constant 1 : index")
        e("  %c2 = index.constant 2 : index")
        e(f"  %n_pan = index.constant {total_panels} : index")
        e(f"  %n_mp = index.constant {n_mp} : index")
        if n_kc > 1:
            e(f"  %n_kc = index.constant {n_kc} : index")
        e(f"  %a_rec_b = index.constant {a_rec_bytes} : index")
        e(f"  %w_rec_b = index.constant {w_rec_bytes} : index")
        e(f"  %c_st_b = index.constant {c_strip_bytes} : index")
        e(f"  %c_hs_b = index.constant {c_half_strip_bytes} : index")
        if mode == "swiglu":
            e(f"  %c_bf16 = buffer.view %c_buf[%orig] : buffer -> view<{c_total_bf16}xbf16>")
            if is_owner:
                if h_tk512:
                    n_kc512 = n_panels // 2
                    e(f"  %h_kc512_b = index.constant {n_mp * 8 * out_strip_bytes} : offset")
                    e(f"  %h_sub_b = index.constant {4 * out_strip_bytes} : offset")
                    e(f"  %h_nbr_d = index.constant {h_m_batches * n_kc512 * n_mp * 8 * out_strip_bytes} : offset")
                else:
                    e(f"  %h_pan_b = index.constant {n_mp * 4 * out_strip_bytes} : offset")
                    e(f"  %h_nbr_d = index.constant {h_m_batches * n_panels * n_mp * 4 * out_strip_bytes} : offset")
        e("  %w_other = index.sub %c1, %w_par : index")
        e("  %c_own_ho = index.mul %w_par, %c_hs_b : index")
        e("  %c_nbr_ho = index.mul %w_other, %c_hs_b : index")
        e("  %fw = scf.for %pan = [%c0 to %n_pan step %c1](%ws_p = %c0 : index) -> (index) {")
        if mode in ("down", "proj"):
            e(f"    %ow, %ov = channel.reserve %oc : channel<{to}> -> (write<{to}>, view<{out_chunk_i32}xi32>)")
        e(f"    %wr0, %wv0 = channel.acquire %w_own_ch : channel<{tw}> -> (read<{tw}>, view<{w_rec_i32}xi32>)")
        e(f"    func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
        e("    %w0_b = index.mul %ws_p, %w_rec_b : index")
        e("    %a0_end, %co0_end, %cn0_end = scf.for %mp = [%c0 to %n_mp step %c1](%a_off = %c0 : index, %co_b = %c_own_ho : index, %cn_b = %c_nbr_ho : index) -> (index, index, index) {")
        e(f"      %ar, %av = channel.acquire %a_ch : channel<{ta}> -> (read<{ta}>, view<{a_rec_i32}xi32>)")
        e("      %a_i32 = index.cast %a_off : index to i32")
        wt_b = 16 * tk * 9 // 8
        e(f"      %wt_s = index.constant {wt_b} : index")
        e("      %ct_s = index.constant 512 : index")
        e(f"      %hnp = index.constant {half_np} : index")
        e("      scf.for %ti = [%c0 to %hnp step %c1] {")
        e("        %wto = index.mul %ti, %wt_s : index")
        e("        %wo_ti = index.add %w0_b, %wto : index")
        e("        %wo_i = index.cast %wo_ti : index to i32")
        e("        %cto = index.mul %ti, %ct_s : index")
        e("        %co_ti = index.add %co_b, %cto : index")
        e("        %co_i = index.cast %co_ti : index to i32")
        e(f"        low.invoke @{pfx}_mma1_first(%a_buf, %a_i32, %w_own_buf, %wo_i, %c_buf, %co_i) : (buffer, i32, buffer, i32, buffer, i32)")
        e("      }")
        e("      scf.for %ti = [%c0 to %hnp step %c1] {")
        e("        %wto = index.mul %ti, %wt_s : index")
        e("        %wo_ti = index.add %w0_b, %wto : index")
        e("        %wo_i = index.cast %wo_ti : index to i32")
        e("        %cto = index.mul %ti, %ct_s : index")
        e("        %cn_ti = index.add %cn_b, %cto : index")
        e("        %cn_i = index.cast %cn_ti : index to i32")
        e(f"        low.invoke @{pfx}_mma1_first(%a_buf, %a_i32, %w_nbr_buf, %wo_i, %c_buf, %cn_i) : (buffer, i32, buffer, i32, buffer, i32)")
        e("      }")
        e(f"      channel.release %ar : read<{ta}>")
        e("      %na = index.sub %a_rec_b, %a_off : index")
        e("      %nco = index.add %co_b, %c_st_b : index")
        e("      %ncn = index.add %cn_b, %c_st_b : index")
        e("      scf.yield %na, %nco, %ncn : index, index, index")
        e("    }")
        e(f"    func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
        e(f"    channel.release %wr0 : read<{tw}>")
        e("    %ws1 = index.sub %c1, %ws_p : index")
        if n_kc > 1:
            e("    %ws_end = scf.for %kc = [%c1 to %n_kc step %c1](%ws = %ws1 : index) -> (index) {")
            e(f"      %wr, %wv = channel.acquire %w_own_ch : channel<{tw}> -> (read<{tw}>, view<{w_rec_i32}xi32>)")
            e(f"      func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
            e("      %w_b = index.mul %ws, %w_rec_b : index")
            e("      %ak_end, %cok_end, %cnk_end = scf.for %mp = [%c0 to %n_mp step %c1](%a_off = %c0 : index, %co_b = %c_own_ho : index, %cn_b = %c_nbr_ho : index) -> (index, index, index) {")
            e(f"        %ar, %av = channel.acquire %a_ch : channel<{ta}> -> (read<{ta}>, view<{a_rec_i32}xi32>)")
            e("        %a_i32 = index.cast %a_off : index to i32")
            wt_b = 16 * tk * 9 // 8
            e(f"        %wt_s = index.constant {wt_b} : index")
            e("        %ct_s = index.constant 512 : index")
            e(f"        %hnp = index.constant {half_np} : index")
            e("        scf.for %ti = [%c0 to %hnp step %c1] {")
            e("          %wto = index.mul %ti, %wt_s : index")
            e("          %wo_ti = index.add %w_b, %wto : index")
            e("          %wo_i = index.cast %wo_ti : index to i32")
            e("          %cto = index.mul %ti, %ct_s : index")
            e("          %co_ti = index.add %co_b, %cto : index")
            e("          %co_i = index.cast %co_ti : index to i32")
            e(f"          low.invoke @{pfx}_mma1_acc(%a_buf, %a_i32, %w_own_buf, %wo_i, %c_buf, %co_i) : (buffer, i32, buffer, i32, buffer, i32)")
            e("        }")
            e(f"        func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
            e("        scf.for %ti = [%c0 to %hnp step %c1] {")
            e("          %wto = index.mul %ti, %wt_s : index")
            e("          %wo_ti = index.add %w_b, %wto : index")
            e("          %wo_i = index.cast %wo_ti : index to i32")
            e("          %cto = index.mul %ti, %ct_s : index")
            e("          %cn_ti = index.add %cn_b, %cto : index")
            e("          %cn_i = index.cast %cn_ti : index to i32")
            e(f"          low.invoke @{pfx}_mma1_acc(%a_buf, %a_i32, %w_nbr_buf, %wo_i, %c_buf, %cn_i) : (buffer, i32, buffer, i32, buffer, i32)")
            e("        }")
            e(f"        func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
            e(f"        channel.release %ar : read<{ta}>")
            e("        %na = index.sub %a_rec_b, %a_off : index")
            e("        %nco = index.add %co_b, %c_st_b : index")
            e("        %ncn = index.add %cn_b, %c_st_b : index")
            e("        scf.yield %na, %nco, %ncn : index, index, index")
            e("      }")
            e(f"      func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
            e(f"      channel.release %wr : read<{tw}>")
            e("      %wnm = index.sub %c1, %ws : index")
            e("      scf.yield %wnm : index")
            e("    }")
            ws_yield = "%ws_end"
        else:
            ws_yield = "%ws1"

        if mode == "swiglu":
            if is_owner:
                if h_tk512:
                    e("    %kc_abs = index.div %pan, %c2 : index")
                    e("    %sub_kc = index.rem %pan, %c2 : index")
                    e("    %p_k0 = index.scale %kc_abs, %h_kc512_b : index, offset -> offset")
                    e("    %p_s0 = index.scale %sub_kc, %h_sub_b : index, offset -> offset")
                    e("    %p_k1 = index.add %h_base, %p_k0 : offset")
                    e("    %p_base = index.add %p_k1, %p_s0 : offset")
                    mp_stride = 8 * out_strip_bytes
                else:
                    e("    %p_k0 = index.scale %pan, %h_pan_b : index, offset -> offset")
                    e("    %p_base = index.add %h_base, %p_k0 : offset")
                    mp_stride = 4 * out_strip_bytes
                for mp in range(n_mp):
                    e(f"    %mb_{mp} = index.constant {mp * c_strip_bf16} : index")
                    e(f"    %hw_{mp}, %hv_{mp} = channel.reserve %oc : channel<{to}> -> (write<{to}>, view<{out_strip_i32}xi32>)")
                    e(f"    func.call @{pfx}_emit_swiglu_strip(%c_bf16, %mb_{mp}, %hv_{mp}) : (view<{c_total_bf16}xbf16>, index, view<{out_strip_i32}xi32>)")
                    e(f"    channel.publish %hw_{mp} : write<{to}>")
                    e(f"    %ao_{mp} = index.constant {mp * mp_stride} : offset")
                    e(f"    %oo_{mp} = index.add %p_base, %ao_{mp} : offset")
                    e(f"    %no_{mp} = index.add %oo_{mp}, %h_nbr_d : offset")
                    e(f"    %rd0_{mp}, %s0_{mp} = channel.acquire %oc : channel<{to}> -> (read<{to}>, view<{out_strip_i32}xi32>)")
                    e(f"    %rd1_{mp}, %s1_{mp} = channel.acquire %o_nbr : channel<{to}> -> (read<{to}>, view<{out_strip_i32}xi32>)")
                    e(f"    %d0_{mp} = buffer.view %o_dram[%oo_{mp}] : buffer -> view<{out_strip_i32}xi32>")
                    e(f"    %d1_{mp} = buffer.view %o_dram[%no_{mp}] : buffer -> view<{out_strip_i32}xi32>")
                    e(
                        f"    %cp0_{mp} = kernel.async.copy %s0_{mp} to %d0_{mp} {{cache_scope = workgroup, "
                        f"cache_temporal = regular, direction = workgroup_to_global}} : "
                        f"view<{out_strip_i32}xi32> to view<{out_strip_i32}xi32> -> kernel.async.token"
                    )
                    e(
                        f"    %cp1_{mp} = kernel.async.copy %s1_{mp} to %d1_{mp} {{cache_scope = workgroup, "
                        f"cache_temporal = regular, direction = workgroup_to_global}} : "
                        f"view<{out_strip_i32}xi32> to view<{out_strip_i32}xi32> -> kernel.async.token"
                    )
                    e(f"    %g_{mp} = kernel.async.group %cp0_{mp}, %cp1_{mp} : kernel.async.token, kernel.async.token -> kernel.async.group")
                    e(f"    kernel.async.wait %g_{mp} {{newer_groups = 0}} : kernel.async.group")
                    e(f"    channel.release %rd0_{mp} : read<{to}>")
                    e(f"    channel.release %rd1_{mp} : read<{to}>")
            else:
                for mp in range(n_mp):
                    e(f"    %mb_{mp} = index.constant {mp * c_strip_bf16} : index")
                    e(f"    %hw_{mp}, %hv_{mp} = channel.reserve %oc : channel<{to}> -> (write<{to}>, view<{out_strip_i32}xi32>)")
                    e(f"    func.call @{pfx}_emit_swiglu_strip(%c_bf16, %mb_{mp}, %hv_{mp}) : (view<{c_total_bf16}xbf16>, index, view<{out_strip_i32}xi32>)")
                    e(f"    channel.publish %hw_{mp} : write<{to}>")
        else:
            e(f"    channel.publish %ow : write<{to}>")
        e(f"    scf.yield {ws_yield} : index")
        e("  }")
        e("  func.return")
        e("}")
        e("")

    if mode == "swiglu":
        emit_sw2_worker(f"{pfx}_worker_owner", is_owner=True)
        emit_sw2_worker(f"{pfx}_worker_peer", is_owner=False)
    else:
        emit_sw2_worker(f"{pfx}_worker", is_owner=False)

    e(f"pipeline.def<kernel> public retain target(@{arr_sym}) @{symbol}() run(%a_arg: buffer, %w_arg: buffer, %o_arg: buffer) {{")
    e("  %a_u, %w_u, %o_u = buffer.assume.noalias %a_arg, %w_arg, %o_arg : buffer, buffer, buffer")
    e("  %a_d, %w_d, %o_d = buffer.assume.alignment %a_u, %w_u, %o_u {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %orig = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e(f"  %c_mt_recs = index.constant {a_mt_recs} : index")
    e(f"  %mt_a_sz = index.constant {a_mt_bytes} : offset")
    e(f"  %mt_w_sz = index.constant {2 * w_rec_bytes} : offset")
    e(f"  %mt_o_sz = index.constant {out_chunk_bytes} : offset")
    e(f"  %a2_sz = index.constant {2 * a_rec_bytes} : offset")
    e(f"  %c_sz = index.constant {c_tile_bytes} : offset")
    e(f"  %w2_sz = index.constant {2 * w_rec_bytes} : offset")
    e("  %s1_sz = index.constant 4 : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_ab_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %mt_a_sz : buffer")
        e(f"  %mt_av_{col} = buffer.view %mt_ab_{col}[%orig] : buffer -> view<{a_mt_recs}x{a_rec_i32}xi32>")
        e(f"  %mt_ac_{col} = channel.bind<fifo> %mt_av_{col}, %c_mt_recs : view<{a_mt_recs}x{a_rec_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mt_wb_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %mt_w_sz : buffer")
        e(f"  %mt_wv_{col} = buffer.view %mt_wb_{col}[%orig] : buffer -> view<2x{w_rec_i32}xi32>")
        e(f"  %mt_wc_{col} = channel.bind<fifo> %mt_wv_{col}, %c2 : view<2x{w_rec_i32}xi32>, index -> channel<{tw}>")
        if mode != "swiglu":
            for r in range(4):
                e(f"  %mt_ob_{col}_{r} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %mt_o_sz : buffer")
                e(f"  %mt_ov_{col}_{r} = buffer.view %mt_ob_{col}_{r}[%orig] : buffer -> view<1x{out_chunk_i32}xi32>")
                e(f"  %mt_oc_{col}_{r} = channel.bind<fifo> %mt_ov_{col}_{r}, %c1 : view<1x{out_chunk_i32}xi32>, index -> channel<{to}>")

    for col in range(8):
        for r in range(4):
            e(f"  %cp_{col}_{r} = pipeline.memory<workgroup>[{col}, {r + 2}] : pool")
            e(f"  %ab_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %a2_sz : buffer")
            e(f"  %av_{col}_{r} = buffer.view %ab_{col}_{r}[%orig] : buffer -> view<2x{a_rec_i32}xi32>")
            e(f"  %ac_{col}_{r} = channel.bind<fifo> %av_{col}_{r}, %c2 : view<2x{a_rec_i32}xi32>, index -> channel<{ta}>")
            e(f"  %cb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %c_sz : buffer")
            if mode in ("down", "proj"):
                e(f"  %ov_{col}_{r} = buffer.view %cb_{col}_{r}[%orig] : buffer -> view<1x{out_chunk_i32}xi32>")
                e(f"  %oc_{col}_{r} = channel.bind<fifo> %ov_{col}_{r}, %c1 : view<1x{out_chunk_i32}xi32>, index -> channel<{to}>")
            e(f"  %wb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %w2_sz : buffer")
            e(f"  %wv_{col}_{r} = buffer.view %wb_{col}_{r}[%orig] : buffer -> view<2x{w_rec_i32}xi32>")
            e(f"  %wc_{col}_{r} = channel.bind<fifo> %wv_{col}_{r}, %c2 : view<2x{w_rec_i32}xi32>, index -> channel<{tw}>")
            if mode == "swiglu":
                own_p = f"%cp_{col}_{(r // 2) * 2}"
                e(f"  %ob_{col}_{r} = buffer.alloca<workgroup> pool({own_p}) align(64) %mt_o_sz : buffer")
                e(f"  %ov_{col}_{r} = buffer.view %ob_{col}_{r}[%orig] : buffer -> view<1x{out_strip_i32}xi32>")
                e(f"  %oc_{col}_{r} = channel.bind<fifo> %ov_{col}_{r}, %c1 : view<1x{out_strip_i32}xi32>, index -> channel<{to}>")
            e(f"  %sb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %s1_sz : buffer")
            e(f"  %sv_{col}_{r} = buffer.view %sb_{col}_{r}[%orig] : buffer -> view<1x1xi32>")
            e(f"  %sc_{col}_{r} = channel.bind<fifo> %sv_{col}_{r}, %c1 : view<1x1xi32>, index -> channel<tile<1xi32>>")

    for mg in range(8):
        e(f"  %ao_{mg} = index.constant {(mg * a_m_batches + a_batch_offset) * n_batches * a_mt_bytes} : offset")
        e(f"  pipeline.strand workers([{mg}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_a_ingress(%a_d, %ao_{mg}, %mt_ac_{mg}) : (buffer, offset, channel<{ta}>) }}")
        dsts = [f"%ac_{2 * ns4 + (mg // 4)}_{mg % 4}" for ns4 in range(4)]
        e(f"  pipeline.strand workers([{mg}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_a_replay(%mt_ac_{mg}, {', '.join(dsts)}) : (channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>) }}")

    for ns4 in range(4):
        for wh in range(2):
            col = 2 * ns4 + wh
            e(f"  %wo_{col} = index.constant {col * w_recs_per_half * w_rec_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_w_ingress(%w_d, %wo_{col}, %mt_wc_{col}) : (buffer, offset, channel<{tw}>) }}")
            r0, r1 = (0, 2) if wh == 0 else (1, 3)
            dsts = [f"%wc_{2 * ns4}_{r0}", f"%wc_{2 * ns4}_{r1}", f"%wc_{2 * ns4 + 1}_{r0}", f"%wc_{2 * ns4 + 1}_{r1}"]
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_w_dist4(%mt_wc_{col}, {', '.join(dsts)}) : (channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>) }}")

    if mode != "swiglu":
        for col in range(8):
            for r in range(4):
                e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_out_fwd1(%oc_{col}_{r}, %mt_oc_{col}_{r}) : (channel<{to}>, channel<{to}>) }}")

        all_mc = ", ".join(f"%mt_oc_{col}_{r}" for col in range(8) for r in range(4))
        all_ty = ", ".join(f"channel<{to}>" for _ in range(32))
        e(f"  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_ert_egress(%o_d, {all_mc}) : (buffer, {all_ty}) }}")

    for col in range(8):
        ns4 = col // 2
        for r in range(4):
            nr = r ^ 1
            par = "%c0" if (r % 2 == 0) else "%c1"
            if mode == "swiglu":
                if r % 2 == 0:
                    mg_own = (col % 2) * 4 + r
                    if h_tk512:
                        base_val = c_byte_offset + (((mg_own * h_m_batches + h_batch_offset) * (n_panels // 2) * n_mp * 8) + ns4) * out_strip_bytes
                    else:
                        base_val = c_byte_offset + (((mg_own * h_m_batches + h_batch_offset) * n_panels * n_mp * 4) + ns4) * out_strip_bytes
                    e(f"  %hb_{col}_{r} = index.constant {base_val} : offset")
                    e(
                        f"  pipeline.strand workers([{col}, {r + 2}], [1, 1], [1, 1]) {{ "
                        f"func.call @{pfx}_worker_owner(%ac_{col}_{r}, %ab_{col}_{r}, %wc_{col}_{r}, %wb_{col}_{r}, %wb_{col}_{nr}, "
                        f"%sc_{col}_{r}, %sc_{col}_{nr}, {par}, %cb_{col}_{r}, %oc_{col}_{r}, %oc_{col}_{nr}, %o_d, %hb_{col}_{r}) : "
                        f"(channel<{ta}>, buffer, channel<{tw}>, buffer, buffer, "
                        f"channel<tile<1xi32>>, channel<tile<1xi32>>, index, buffer, channel<{to}>, channel<{to}>, buffer, offset) }}"
                    )
                else:
                    e(
                        f"  pipeline.strand workers([{col}, {r + 2}], [1, 1], [1, 1]) {{ "
                        f"func.call @{pfx}_worker_peer(%ac_{col}_{r}, %ab_{col}_{r}, %wc_{col}_{r}, %wb_{col}_{r}, %wb_{col}_{nr}, "
                        f"%sc_{col}_{r}, %sc_{col}_{nr}, {par}, %cb_{col}_{r}, %oc_{col}_{r}) : "
                        f"(channel<{ta}>, buffer, channel<{tw}>, buffer, buffer, "
                        f"channel<tile<1xi32>>, channel<tile<1xi32>>, index, buffer, channel<{to}>) }}"
                    )
            else:
                e(
                    f"  pipeline.strand workers([{col}, {r + 2}], [1, 1], [1, 1]) {{ "
                    f"func.call @{pfx}_worker(%ac_{col}_{r}, %ab_{col}_{r}, %wc_{col}_{r}, %wb_{col}_{r}, %wb_{col}_{nr}, "
                    f"%sc_{col}_{r}, %sc_{col}_{nr}, {par}, %cb_{col}_{r}, %oc_{col}_{r}) : "
                    f"(channel<{ta}>, buffer, channel<{tw}>, buffer, buffer, "
                    f"channel<tile<1xi32>>, channel<tile<1xi32>>, index, buffer, channel<{to}>) }}"
                )
    e("}")
    return "\n".join(L) + "\n"


def emit_npu_gemm_module(
    symbol: str,
    mode: str,
    M: int = 512,
    K: int = 5120,
    N: int = 8704,
    tk: int = 256,
    c_byte_offset: int = 0,
    m_batches: int = 1,
    a_m_batches: int | None = None,
    a_batch_offset: int = 0,
    h_m_batches: int | None = None,
    h_batch_offset: int = 0,
    c_m_batches: int | None = None,
    c_batch_offset: int = 0,
    peer_pingpong: bool = False,
    ert_egress: bool = True,
    h_tk512: bool = False,
) -> str:
    """Emit a self-contained 32-core AIE2P kernel module."""
    assert mode in ("swiglu", "down", "proj"), f"unsupported mode: {mode}"
    assert M == 512 * m_batches, f"M must be 512 * m_batches ({512 * m_batches}), got {M}"
    assert m_batches >= 1 and tk in (256, 512), f"unsupported m_batches={m_batches}, tk={tk}"
    assert c_byte_offset % 64 == 0, f"c_byte_offset must be 64B aligned, got {c_byte_offset}"
    if a_m_batches is None:
        a_m_batches = m_batches
    if h_m_batches is None:
        h_m_batches = m_batches
    if c_m_batches is None:
        c_m_batches = m_batches
    assert a_batch_offset + m_batches <= a_m_batches
    assert h_batch_offset + m_batches <= h_m_batches
    assert c_batch_offset + m_batches <= c_m_batches

    tm = 128
    tn = 32 if tk == 512 else 64
    n_mp = 8
    half_mp = 4
    np_cnt = tn // 16
    k_steps = tk // 8  # 32 for tk=256, 64 for tk=512
    n_unit = 8 * tn    # 512 for tn=64, 256 for tn=32

    if mode == "swiglu":
        assert tk == 256 and K % tk == 0 and N % 256 == 0
        n_batches = 1
        n_panels = N // 256
        n_kc = K // tk
        out_chunk_bytes = 16 * 32 * 9 // 8  # 576 B
        out_chunk_i32 = out_chunk_bytes // 4  # 144
        peer_slots = 1
    elif mode == "proj":
        assert K % tk == 0 and N % n_unit == 0
        n_batches = 1
        n_panels = N // n_unit
        n_kc = K // tk
        out_chunk_bytes = 1024 if (peer_pingpong or tn == 32) else 2048
        out_chunk_i32 = out_chunk_bytes // 4
        peer_slots = 2 if peer_pingpong else 1
    else:
        assert K % (2 * tk) == 0 and N % n_unit == 0
        n_batches = 2
        k_half = K // 2
        n_panels = N // n_unit
        n_kc = k_half // tk
        out_chunk_bytes = 1024 if (peer_pingpong or tn == 32) else 2048
        out_chunk_i32 = out_chunk_bytes // 4
        peer_slots = 2 if peer_pingpong else 1

    assert n_panels <= 63, f"n_panels={n_panels} exceeds AIE2P 6-bit replay credit limit (63)"

    total_a_batches = m_batches * n_batches
    a_rec_bytes = 16 * tk * 9 // 8  # 4608 B (tk=256) or 9216 B (tk=512)
    a_rec_i32 = a_rec_bytes // 4
    w_rec_bytes = tn * tk * 9 // 8  # 18432 B
    w_rec_i32 = w_rec_bytes // 4    # 4608
    c_tile_bytes = tm * tn * 2      # 16384 B (tn=64) or 8192 B (tn=32)
    c_tile_i32 = c_tile_bytes // 4
    c_strip_bf16 = 16 * tn          # 1024 bf16 (tn=64) or 512 bf16 (tn=32)
    c_strip_bytes = c_strip_bf16 * 2
    c_total_bf16 = tm * tn          # 8192 bf16 (tn=64) or 4096 bf16 (tn=32)
    assert 2 * a_rec_bytes + c_tile_bytes + 2 * w_rec_bytes + 4 <= 65536, (
        f"Core SRAM overflow: A2={2 * a_rec_bytes} + C={c_tile_bytes} + W2={2 * w_rec_bytes} + 4 > 65536"
    )

    a_mt_recs = n_kc * half_mp
    a_mt_bytes = a_mt_recs * a_rec_bytes
    total_panels = total_a_batches * n_panels
    use_ert = (
        ert_egress
        and mode in ("down", "proj")
        and (a_mt_bytes + 2 * w_rec_bytes + 4 * c_tile_bytes <= 512 * 1024)
    )
    assert a_mt_bytes + 2 * w_rec_bytes + (4 * c_tile_bytes if use_ert else 0) <= 512 * 1024, (
        f"MemTile SRAM overflow: A={a_mt_bytes} + W2={2 * w_rec_bytes}"
        f"{f' + C4={4 * c_tile_bytes}' if use_ert else ''} > 524288"
    )

    w_recs_per_ns = n_batches * n_panels * n_kc
    w_total_recs = m_batches * w_recs_per_ns
    pfx = symbol
    arr_sym = f"{pfx}_array"
    core_sym = f"{pfx}_core"
    ta = f"tile<{a_rec_i32}xi32>"
    tw = f"tile<{w_rec_i32}xi32>"
    to = f"tile<{out_chunk_i32}xi32>"
    tc_own = f"tile<{c_tile_i32}xi32>"

    L: list[str] = []
    e = L.append

    e(f"aie2p.target<array> @{arr_sym}")
    e(f"aie2p.target<core> @{core_sym}")
    e("")

    _emit_mma_2row_zacc_fn(L, core_sym, f"{pfx}_mma_2row", np_cnt, k_steps, inline=True)
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @{pfx}_set_rnd() asm {{"
    )
    e("  set.rounding 12")
    e("  return")
    e("}")
    e("")

    if mode == "swiglu":
        e(
            f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @{pfx}_vmul_bf16x64_f32("
            "%a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {"
        )
        e("  %ctrl = mova.i32 60")
        e("  %a_lo = slice %a[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e("  %b_lo = slice %b[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e("  %p_lo4 = vmul.bf16x32 %a_lo, %b_lo, %ctrl")
        e("  %r_lo = slice %p_lo4[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e("  %a_hi = slice %a[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e("  %b_hi = slice %b[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
        e("  %p_hi4 = vmul.bf16x32 %a_hi, %b_hi, %ctrl")
        e("  %r_hi = slice %p_hi4[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
        e("  %r = concat(%r_lo, %r_hi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        e("  return %r")
        e("}")
        e("")

        e(
            f"func.def @{pfx}_emit_swiglu_strip("
            f"%c_bf16: view<{c_total_bf16}xbf16>, %m_base: index, %dst_i32: view<{out_chunk_i32}xi32>) {{"
        )
        e("  %half_b = vector.splatf 0.5 : vector<64xbf16>")
        e("  %one_v = vector.splatf 1.0 : vector<64xf32>")
        e(
            "  %schema = encoding.define #encoding.operand<element_format=bfp16ebs8, "
            "payload_elements=64, payload_packing=target_fragment, payload_registers=18, "
            "rounding=flush_subnormal> : encoding<schema>"
        )
        e(f"  %dst_i8 = view.bitcast %dst_i32 : view<{out_chunk_i32}xi32> -> view<{out_chunk_bytes}xi8>")
        e("  %c0 = index.constant 0 : index")
        e("  %c1 = index.constant 1 : index")
        e("  %c2 = index.constant 2 : index")
        e("  %c8 = index.constant 8 : index")
        e("  %c64 = index.constant 64 : index")
        e("  %c72 = index.constant 72 : index")
        e("  %c128 = index.constant 128 : index")
        e("  %c256 = index.constant 256 : index")
        e("  %c512 = index.constant 512 : index")
        e("  scf.for %bi = [%c0 to %c8 step %c1] {")
        e("    %ki = index.div %bi, %c2 : index")
        e("    %half = index.rem %bi, %c2 : index")
        e("    %np_loc = index.div %ki, %c2 : index")
        e("    %hn = index.rem %ki, %c2 : index")
        e("    %o0 = index.mul %np_loc, %c256 : index")
        e("    %o1 = index.madd %half, %c128, %o0 : index")
        e("    %bo = index.madd %hn, %c64, %o1 : index")
        e("    %gi = index.add %m_base, %bo : index")
        e("    %ui = index.add %gi, %c512 : index")
        e(f"    %vg = vector.load %c_bf16[%gi] : view<{c_total_bf16}xbf16> -> vector<64xbf16>")
        e(f"    %vu = vector.load %c_bf16[%ui] : view<{c_total_bf16}xbf16> -> vector<64xbf16>")
        e(f"    %hg = low.invoke @{pfx}_vmul_bf16x64_f32(%vg, %half_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %th = vector.tanhf<afn> %hg : vector<64xf32>")
        e("    %s0 = vector.addf %th, %one_v : vector<64xf32>")
        e("    %hg_b = vector.fptrunc<daz> %hg : vector<64xf32> to vector<64xbf16>")
        e("    %s0_b = vector.fptrunc<daz> %s0 : vector<64xf32> to vector<64xbf16>")
        e(f"    %s1 = low.invoke @{pfx}_vmul_bf16x64_f32(%hg_b, %s0_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %s1_b = vector.fptrunc<daz> %s1 : vector<64xf32> to vector<64xbf16>")
        e(f"    %vh = low.invoke @{pfx}_vmul_bf16x64_f32(%s1_b, %vu) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
        e("    %enc = vector.encode %vh using %schema : vector<64xf32>, encoding<schema> -> vector<72xi8>")
        e("    %do = index.mul %bi, %c72 : index")
        e(f"    vector.store %enc, %dst_i8[%do] : vector<72xi8>, view<{out_chunk_bytes}xi8>")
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

    e(f"func.def inline @{pfx}_a_ingress(%input: buffer, %base_off: offset, %mt_ch: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %total = index.constant {total_a_batches * a_mt_recs} : index")
    e(f"  %rec_b = index.constant {a_rec_bytes} : offset")
    e("  scf.for %rec = [%c0 to %total step %c1] {")
    e("    %rel = index.scale %rec, %rec_b : index, offset -> offset")
    e("    %off = index.add %base_off, %rel : offset")
    e(f"    %ext = buffer.view %input[%off] : buffer -> view<{a_rec_i32}xi32>")
    e(f"    %wr, %dst = channel.reserve %mt_ch : channel<{ta}> -> (write<{ta}>, view<{a_rec_i32}xi32>)")
    e(
        f"    %cp = kernel.async.copy %ext to %dst {{cache_scope = workgroup, "
        f"cache_temporal = regular, direction = global_to_workgroup}} : "
        f"view<{a_rec_i32}xi32> to view<{a_rec_i32}xi32> -> kernel.async.token"
    )
    e("    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %grp {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %wr : write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"func.def inline @{pfx}_a_fwd4(%cur: read<{ta}>, "
        f"%d0: channel<{ta}>, %d1: channel<{ta}>, %d2: channel<{ta}>, %d3: channel<{ta}>) -> (read<{ta}>) {{"
    )
    e(
        f"  %keep, %r0, %r1, %r2, %r3 = channel.fanout %cur : read<{ta}> -> "
        f"(read<{ta}>, read<{ta}>, read<{ta}>, read<{ta}>, read<{ta}>)"
    )
    for i in range(4):
        e(f"  %w{i}, %p{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{a_rec_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e(f"  func.return %keep : read<{ta}>")
    e("}")
    e("")

    e(
        f"func.def inline @{pfx}_a_replay(%src: channel<{ta}>, "
        f"%d0: channel<{ta}>, %d1: channel<{ta}>, %d2: channel<{ta}>, %d3: channel<{ta}>) {{"
    )
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %reps = index.constant {n_panels} : index")
    ind = "  "
    if total_a_batches > 1:
        e(f"  %nb = index.constant {total_a_batches} : index")
        e("  scf.for %b = [%c0 to %nb step %c1] {")
        ind = "    "
    for i in range(a_mt_recs):
        e(f"{ind}%rd_{i}, %pay_{i} = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{a_rec_i32}xi32>)")
    ret_in = ", ".join(f"%k_{i} = %rd_{i} : read<{ta}>" for i in range(a_mt_recs))
    ret_ty = ", ".join(f"read<{ta}>" for _ in range(a_mt_recs))
    ret_out = ", ".join(f"%e_{i}" for i in range(a_mt_recs))
    e(f"{ind}{ret_out} = scf.for %rep = [%c0 to %reps step %c1]({ret_in}) -> ({ret_ty}) {{")
    for i in range(a_mt_recs):
        e(
            f"{ind}  %n_{i} = func.call @{pfx}_a_fwd4(%k_{i}, %d0, %d1, %d2, %d3) : "
            f"(read<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>) -> (read<{ta}>)"
        )
    e(f"{ind}  scf.yield {', '.join(f'%n_{i}' for i in range(a_mt_recs))} : {ret_ty}")
    e(f"{ind}}}")
    for i in range(a_mt_recs):
        e(f"{ind}channel.release %e_{i} : read<{ta}>")
    if total_a_batches > 1:
        e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @{pfx}_w_ingress(%input: buffer, %base_off: offset, %mt_ch: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %total = index.constant {w_total_recs} : index")
    if m_batches > 1:
        e(f"  %period = index.constant {w_recs_per_ns} : index")
        e(f"  %rec_b = index.constant {w_rec_bytes} : index")
    else:
        e(f"  %rec_b = index.constant {w_rec_bytes} : offset")
    e("  scf.for %rec = [%c0 to %total step %c1] {")
    if m_batches > 1:
        e("    %w_idx = index.rem %rec, %period : index")
        e("    %rel_i = index.mul %w_idx, %rec_b : index")
        e("    %rel = index.cast %rel_i : index to offset")
    else:
        e("    %rel = index.scale %rec, %rec_b : index, offset -> offset")
    e("    %off = index.add %base_off, %rel : offset")
    e(f"    %ext = buffer.view %input[%off] : buffer -> view<{w_rec_i32}xi32>")
    e(f"    %wr, %dst = channel.reserve %mt_ch : channel<{tw}> -> (write<{tw}>, view<{w_rec_i32}xi32>)")
    e(
        f"    %cp = kernel.async.copy %ext to %dst {{cache_scope = workgroup, "
        f"cache_temporal = regular, direction = global_to_workgroup}} : "
        f"view<{w_rec_i32}xi32> to view<{w_rec_i32}xi32> -> kernel.async.token"
    )
    e("    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %grp {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %wr : write<{tw}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"func.def inline @{pfx}_w_dist4(%src: channel<{tw}>, "
        f"%d0: channel<{tw}>, %d1: channel<{tw}>, %d2: channel<{tw}>, %d3: channel<{tw}>) {{"
    )
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %total = index.constant {w_total_recs} : index")
    e("  scf.for %rec = [%c0 to %total step %c1] {")
    e(f"    %rd, %pay = channel.acquire %src : channel<{tw}> -> (read<{tw}>, view<{w_rec_i32}xi32>)")
    e(f"    %r0, %r1, %r2, %r3 = channel.fanout %rd : read<{tw}> -> (read<{tw}>, read<{tw}>, read<{tw}>, read<{tw}>)")
    for i in range(4):
        e(f"    %w{i}, %p{i} = channel.reserve %d{i} : channel<{tw}> -> (write<{tw}>, view<{w_rec_i32}xi32>)")
    for i in range(4):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tw}>, write<{tw}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    def emit_worker(fn_name: str, is_owner: bool) -> None:
        if mode == "swiglu":
            out_sig = f"%out_ch0: channel<{to}>, %out_ch1: channel<{to}>"
            extra = (
                f", %o_nbr_ch0: channel<{to}>, %o_nbr_ch1: channel<{to}>, "
                f"%o_dram: buffer, %h_even_base: offset"
                if is_owner
                else ""
            )
        else:
            out_ch_ty = f"channel<{tc_own}>" if is_owner else f"channel<{to}>"
            out_sig = f"%out_ch: {out_ch_ty}"
            extra = f", %o_nbr_ch: channel<{to}>, %o_dram: buffer, %o_own_base: offset, %o_nbr_base: offset" if is_owner else ""

        e(
            f"func.def inline @{fn_name}(%a_own_ch: channel<{ta}>, %a_own_buf: buffer, %a_nbr_buf: buffer, "
            f"%w_ch: channel<{tw}>, %w_buf: buffer, %ns_tx: channel<tile<1xi32>>, %ns_rx: channel<tile<1xi32>>, "
            f"%ns_par: index, %c_buf: buffer, {out_sig}{extra}) {{"
        )
        e(f"  low.invoke @{pfx}_set_rnd() : ()")
        e("  %orig = index.constant 0 : offset")
        e("  %c0 = index.constant 0 : index")
        e("  %c1 = index.constant 1 : index")
        e("  %c2 = index.constant 2 : index")
        e("  %z0 = scalar.constant 0 : i32")
        e("  %z1 = scalar.constant 1 : i32")
        e(f"  %n_pan = index.constant {total_a_batches * n_panels} : index")
        e(f"  %half_mp = index.constant {half_mp} : index")
        e(f"  %a_rec_b = index.constant {a_rec_bytes} : index")
        e(f"  %w_rec_b = index.constant {w_rec_bytes} : index")
        e(f"  %c_st_b = index.constant {c_strip_bytes} : index")
        e(f"  %n_kc = index.constant {n_kc} : index")
        if mode == "swiglu":
            if is_owner:
                if h_tk512:
                    assert n_panels % 2 == 0
                    e(f"  %h_kc512_b = index.constant {64 * out_chunk_bytes} : offset")
                    e(f"  %h_sub_b = index.constant {8 * out_chunk_bytes} : offset")
                    e(f"  %h_odd_d = index.constant {h_m_batches * (n_panels // 2) * 64 * out_chunk_bytes} : offset")
                else:
                    e(f"  %h_pan_b = index.constant {32 * out_chunk_bytes} : offset")
                    e(f"  %h_odd_d = index.constant {h_m_batches * n_panels * 32 * out_chunk_bytes} : offset")
                e(f"  %h_nbr_d = index.constant {out_chunk_bytes} : offset")
            e(f"  %c_bf16 = buffer.view %c_buf[%orig] : buffer -> view<{c_total_bf16}xbf16>")
        else:
            n_out_chunks = c_tile_bytes // out_chunk_bytes  # 8
            n16 = out_chunk_i32 // 16  # 32
            e(f"  %n_chunks = index.constant {n_out_chunks} : index")
            if is_owner:
                e(f"  %chk_b = index.constant {out_chunk_bytes} : offset")
                e(f"  %cp_b = index.constant {c_tile_bytes} : offset")
            else:
                e("  %c16 = index.constant 16 : index")
                e(f"  %chk_i32 = index.constant {out_chunk_i32} : index")
                e(f"  %n16 = index.constant {n16} : index")
                e(f"  %c_i32 = buffer.view %c_buf[%orig] : buffer -> view<{c_tile_i32}xi32>")

        e("  %ns_other = index.sub %c1, %ns_par : index")
        e("  %fw, %fa = scf.for %pan = [%c0 to %n_pan step %c1](%ws_p = %c0 : index, %as_p = %c0 : index) -> (index, index) {")
        e("    %ws_end, %as_end = scf.for %kc = [%c0 to %n_kc step %c1](%ws = %ws_p : index, %as_k = %as_p : index) -> (index, index) {")
        e("      %is_f = index.cmp eq, %kc, %c0 : index")
        e("      %zf = scf.select %is_f, %z1, %z0 : i32")
        e(f"      %wr, %wv = channel.acquire %w_ch : channel<{tw}> -> (read<{tw}>, view<{w_rec_i32}xi32>)")
        e("      %w_b = index.mul %ws, %w_rec_b : index")
        e("      %w_i32 = index.cast %w_b : index to i32")
        e("      %as_next = scf.for %as = [%c0 to %half_mp step %c1](%aslot = %as_k : index) -> (index) {")
        e("        %as2 = index.mul %as, %c2 : index")
        e("        %m_own = index.add %as2, %ns_par : index")
        e("        %m_nbr = index.add %as2, %ns_other : index")
        e("        %c_own_b = index.mul %m_own, %c_st_b : index")
        e("        %c_own_i32 = index.cast %c_own_b : index to i32")
        e("        %c_nbr_b = index.mul %m_nbr, %c_st_b : index")
        e("        %c_nbr_i32 = index.cast %c_nbr_b : index to i32")
        e(f"        %ar, %av = channel.acquire %a_own_ch : channel<{ta}> -> (read<{ta}>, view<{a_rec_i32}xi32>)")
        e("        %a_b = index.mul %aslot, %a_rec_b : index")
        e("        %a_i32 = index.cast %a_b : index to i32")
        e(f"        func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
        e(f"        low.invoke @{pfx}_mma_2row(%a_own_buf, %a_nbr_buf, %a_i32, %w_buf, %w_i32, %c_buf, %c_own_i32, %c_nbr_i32, %zf) : (buffer, buffer, i32, buffer, i32, buffer, i32, i32, i32)")
        e(f"        func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
        e(f"        channel.release %ar : read<{ta}>")
        e("        %anm = index.sub %c1, %aslot : index")
        e("        scf.yield %anm : index")
        e("      }")
        e(f"      channel.release %wr : read<{tw}>")
        e("      %wnm = index.sub %c1, %ws : index")
        e("      scf.yield %wnm, %as_next : index, index")
        e("    }")
        ws_yield, as_yield = "%ws_end", "%as_end"

        if mode == "swiglu":
            if is_owner:
                if h_tk512:
                    e("    %kc_abs = index.div %pan, %c2 : index")
                    e("    %sub_kc = index.rem %pan, %c2 : index")
                    e("    %po_k = index.scale %kc_abs, %h_kc512_b : index, offset -> offset")
                    e("    %po_s = index.scale %sub_kc, %h_sub_b : index, offset -> offset")
                    e("    %po = index.add %po_k, %po_s : offset")
                else:
                    e("    %po = index.scale %pan, %h_pan_b : index, offset -> offset")
                e("    %p_even = index.add %h_even_base, %po : offset")
                e("    %p_odd = index.add %p_even, %h_odd_d : offset")
                # Unrolled 8-strip ping-pong egress over two disjoint 576 B channels
                # (oc0 for even strips, oc1 for odd strips) so compute(mp+1) overlaps DMA(mp).
                as_stride = 16 * out_chunk_bytes if h_tk512 else 8 * out_chunk_bytes
                for mp in range(n_mp):
                    ch_o = "%out_ch0" if (mp % 2 == 0) else "%out_ch1"
                    ch_n = "%o_nbr_ch0" if (mp % 2 == 0) else "%o_nbr_ch1"
                    e(f"    %mb_{mp} = index.constant {mp * c_strip_bf16} : index")
                    e(f"    %ow_{mp}, %ov_{mp} = channel.reserve {ch_o} : channel<{to}> -> (write<{to}>, view<{out_chunk_i32}xi32>)")
                    e(f"    func.call @{pfx}_emit_swiglu_strip(%c_bf16, %mb_{mp}, %ov_{mp}) : (view<{c_total_bf16}xbf16>, index, view<{out_chunk_i32}xi32>)")
                    e(f"    channel.publish %ow_{mp} : write<{to}>")
                    if mp > 0:
                        pm = mp - 1
                        e(f"    kernel.async.wait %g_{pm} {{newer_groups = 0}} : kernel.async.group")
                        e(f"    channel.release %rd0_{pm} : read<{to}>")
                        e(f"    channel.release %rd1_{pm} : read<{to}>")
                    as_o = mp // 2
                    p_par = "%p_odd" if (mp % 2 == 1) else "%p_even"
                    e(f"    %ao_{mp} = index.constant {as_o * as_stride} : offset")
                    e(f"    %oo_{mp} = index.add {p_par}, %ao_{mp} : offset")
                    e(f"    %no_{mp} = index.add %oo_{mp}, %h_nbr_d : offset")
                    e(f"    %rd0_{mp}, %s0_{mp} = channel.acquire {ch_o} : channel<{to}> -> (read<{to}>, view<{out_chunk_i32}xi32>)")
                    e(f"    %rd1_{mp}, %s1_{mp} = channel.acquire {ch_n} : channel<{to}> -> (read<{to}>, view<{out_chunk_i32}xi32>)")
                    e(f"    %d0_{mp} = buffer.view %o_dram[%oo_{mp}] : buffer -> view<{out_chunk_i32}xi32>")
                    e(f"    %d1_{mp} = buffer.view %o_dram[%no_{mp}] : buffer -> view<{out_chunk_i32}xi32>")
                    e(
                        f"    %cp0_{mp} = kernel.async.copy %s0_{mp} to %d0_{mp} {{cache_scope = workgroup, "
                        f"cache_temporal = regular, direction = workgroup_to_global}} : "
                        f"view<{out_chunk_i32}xi32> to view<{out_chunk_i32}xi32> -> kernel.async.token"
                    )
                    e(
                        f"    %cp1_{mp} = kernel.async.copy %s1_{mp} to %d1_{mp} {{cache_scope = workgroup, "
                        f"cache_temporal = regular, direction = workgroup_to_global}} : "
                        f"view<{out_chunk_i32}xi32> to view<{out_chunk_i32}xi32> -> kernel.async.token"
                    )
                    e(f"    %g_{mp} = kernel.async.group %cp0_{mp}, %cp1_{mp} : kernel.async.token, kernel.async.token -> kernel.async.group")
                last_mp = n_mp - 1
                e(f"    kernel.async.wait %g_{last_mp} {{newer_groups = 0}} : kernel.async.group")
                e(f"    channel.release %rd0_{last_mp} : read<{to}>")
                e(f"    channel.release %rd1_{last_mp} : read<{to}>")
            else:
                for mp in range(n_mp):
                    ch_o = "%out_ch0" if (mp % 2 == 0) else "%out_ch1"
                    e(f"    %mb_{mp} = index.constant {mp * c_strip_bf16} : index")
                    e(f"    %ow_{mp}, %ov_{mp} = channel.reserve {ch_o} : channel<{to}> -> (write<{to}>, view<{out_chunk_i32}xi32>)")
                    e(f"    func.call @{pfx}_emit_swiglu_strip(%c_bf16, %mb_{mp}, %ov_{mp}) : (view<{c_total_bf16}xbf16>, index, view<{out_chunk_i32}xi32>)")
                    e(f"    channel.publish %ow_{mp} : write<{to}>")
        else:
            if is_owner:
                e("    %po = index.scale %pan, %cp_b : index, offset -> offset")
                e("    %p_own = index.add %o_own_base, %po : offset")
                e("    %p_nbr = index.add %o_nbr_base, %po : offset")
                # Zero-copy 16 KB own-C DMA burst directly from %c_buf channel
                e(f"    %ow0, %ov0 = channel.reserve %out_ch : channel<{tc_own}> -> (write<{tc_own}>, view<{c_tile_i32}xi32>)")
                e(f"    channel.publish %ow0 : write<{tc_own}>")
                e(f"    %rd0, %s0 = channel.acquire %out_ch : channel<{tc_own}> -> (read<{tc_own}>, view<{c_tile_i32}xi32>)")
                e(f"    %d0 = buffer.view %o_dram[%p_own] : buffer -> view<{c_tile_i32}xi32>")
                e(
                    f"    %cp0 = kernel.async.copy %s0 to %d0 {{cache_scope = workgroup, "
                    f"cache_temporal = regular, direction = workgroup_to_global}} : "
                    f"view<{c_tile_i32}xi32> to view<{c_tile_i32}xi32> -> kernel.async.token"
                )
                e("    %g0 = kernel.async.group %cp0 : kernel.async.token -> kernel.async.group")
                e("    kernel.async.wait %g0 {newer_groups = 0} : kernel.async.group")
                e(f"    channel.release %rd0 : read<{tc_own}>")
                e("    scf.for %chk = [%c0 to %n_chunks step %c1] {")
                e("      %mo = index.scale %chk, %chk_b : index, offset -> offset")
                e("      %no = index.add %p_nbr, %mo : offset")
                e(f"      %rd1, %s1 = channel.acquire %o_nbr_ch : channel<{to}> -> (read<{to}>, view<{out_chunk_i32}xi32>)")
                e(f"      %d1 = buffer.view %o_dram[%no] : buffer -> view<{out_chunk_i32}xi32>")
                e(
                    f"      %cp1 = kernel.async.copy %s1 to %d1 {{cache_scope = workgroup, "
                    f"cache_temporal = regular, direction = workgroup_to_global}} : "
                    f"view<{out_chunk_i32}xi32> to view<{out_chunk_i32}xi32> -> kernel.async.token"
                )
                e("      %g1 = kernel.async.group %cp1 : kernel.async.token -> kernel.async.group")
                e("      kernel.async.wait %g1 {newer_groups = 0} : kernel.async.group")
                e(f"      channel.release %rd1 : read<{to}>")
                e("    }")
            else:
                e("    scf.for %chk = [%c0 to %n_chunks step %c1] {")
                e("      %mb = index.mul %chk, %chk_i32 : index")
                e(f"      %ow, %ov = channel.reserve %out_ch : channel<{to}> -> (write<{to}>, view<{out_chunk_i32}xi32>)")
                e("      scf.for %qi = [%c0 to %n16 step %c1] {")
                e("        %qo = index.mul %qi, %c16 : index")
                e("        %si = index.add %mb, %qo : index")
                e(f"        %vq = vector.load %c_i32[%si] : view<{c_tile_i32}xi32> -> vector<16xi32>")
                e(f"        vector.store %vq, %ov[%qo] : vector<16xi32>, view<{out_chunk_i32}xi32>")
                e("      }")
                e(f"      channel.publish %ow : write<{to}>")
                e("    }")

        e(f"    scf.yield {ws_yield}, {as_yield} : index, index")
        e("  }")
        e("  func.return")
        e("}")
        e("")

    if use_ert:
        # 32 pure DISTRIBUTION strands: 16 KB Core -> MemTile (4 per MemTile + 2 ingress = 6 S2MM queues).
        e(f"func.def inline @{pfx}_c_fwd1(%src: channel<{tc_own}>, %dst: channel<{tc_own}>) {{")
        e("  %c0 = index.constant 0 : index")
        e("  %c1 = index.constant 1 : index")
        e(f"  %total = index.constant {total_panels} : index")
        e("  scf.for %i = [%c0 to %total step %c1] {")
        e(f"    %rd0, %sp0 = channel.acquire %src : channel<{tc_own}> -> (read<{tc_own}>, view<{c_tile_i32}xi32>)")
        e(f"    %wr0, %dp0 = channel.reserve %dst : channel<{tc_own}> -> (write<{tc_own}>, view<{c_tile_i32}xi32>)")
        e(f"    channel.copy %rd0 -> %wr0 : read<{tc_own}>, write<{tc_own}>")
        e("  }")
        e("  func.return")
        e("}")
        e("")

        # Single unrolled ERT CONFIGURATION strand draining 32 MemTile 16 KB C channels asynchronously from compute cores.
        ch_params = [f"%m_{col}_{r}: channel<{tc_own}>" for col in range(8) for r in range(4)]
        e(f"func.def inline @{pfx}_ert_egress(%o_dram: buffer, {', '.join(ch_params)}) {{")
        if total_panels <= 60:
            row_groups = ((0, 2), (1, 3))
        else:
            row_groups = ((0, 2, 1, 3),)
        for pan in range(total_panels):
            for gi, rows in enumerate(row_groups):
                cps: list[str] = []
                rds: list[str] = []
                for col in range(8):
                    for r in rows:
                        off_val = (
                            c_byte_offset
                            + (((col * 4 + r) * c_m_batches + c_batch_offset) * n_batches * n_panels + pan)
                            * c_tile_bytes
                        )
                        tag = f"p{pan}_g{gi}_{col}_{r}"
                        e(f"  %o_{tag} = index.constant {off_val} : offset")
                        e(f"  %rd_{tag}, %s_{tag} = channel.acquire %m_{col}_{r} : channel<{tc_own}> -> (read<{tc_own}>, view<{c_tile_i32}xi32>)")
                        e(f"  %d_{tag} = buffer.view %o_dram[%o_{tag}] : buffer -> view<{c_tile_i32}xi32>")
                        e(
                            f"  %cp_{tag} = kernel.async.copy %s_{tag} to %d_{tag} "
                            f"{{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : "
                            f"view<{c_tile_i32}xi32> to view<{c_tile_i32}xi32> -> kernel.async.token"
                        )
                        cps.append(f"%cp_{tag}")
                        rds.append(f"%rd_{tag}")
                e(
                    f"  %g_p{pan}_{gi} = kernel.async.group {', '.join(cps)} : "
                    f"{', '.join(['kernel.async.token'] * len(cps))} -> kernel.async.group"
                )
                e(f"  kernel.async.wait %g_p{pan}_{gi} {{newer_groups = 0}} : kernel.async.group")
                for rd in rds:
                    e(f"  channel.release {rd} : read<{tc_own}>")
        e("  func.return")
        e("}")
        e("")

        # Uniform 32-core compute worker: zero peer copy, zero egress wait (overlapped via c_fwd1 + ERT egress).
        e(
            f"func.def inline @{pfx}_worker(%a_own_ch: channel<{ta}>, %a_own_buf: buffer, %a_nbr_buf: buffer, "
            f"%w_ch: channel<{tw}>, %w_buf: buffer, %ns_tx: channel<tile<1xi32>>, %ns_rx: channel<tile<1xi32>>, "
            f"%ns_par: index, %c_buf: buffer, %cc: channel<{tc_own}>) {{"
        )
        e(f"  low.invoke @{pfx}_set_rnd() : ()")
        e("  %c0 = index.constant 0 : index")
        e("  %c1 = index.constant 1 : index")
        e("  %c2 = index.constant 2 : index")
        e("  %z0 = scalar.constant 0 : i32")
        e("  %z1 = scalar.constant 1 : i32")
        e(f"  %n_pan = index.constant {total_panels} : index")
        e(f"  %half_mp = index.constant {half_mp} : index")
        e(f"  %a_rec_b = index.constant {a_rec_bytes} : index")
        e(f"  %w_rec_b = index.constant {w_rec_bytes} : index")
        e(f"  %c_st_b = index.constant {c_strip_bytes} : index")
        e(f"  %n_kc = index.constant {n_kc} : index")
        e("  %ns_other = index.sub %c1, %ns_par : index")
        e("  %fw, %fa = scf.for %pan = [%c0 to %n_pan step %c1](%ws_p = %c0 : index, %as_p = %c0 : index) -> (index, index) {")
        e(f"    %cw, %cv = channel.reserve %cc : channel<{tc_own}> -> (write<{tc_own}>, view<{c_tile_i32}xi32>)")
        e("    %ws_end, %as_end = scf.for %kc = [%c0 to %n_kc step %c1](%ws = %ws_p : index, %as_k = %as_p : index) -> (index, index) {")
        e("      %is_f = index.cmp eq, %kc, %c0 : index")
        e("      %zf = scf.select %is_f, %z1, %z0 : i32")
        e(f"      %wr, %wv = channel.acquire %w_ch : channel<{tw}> -> (read<{tw}>, view<{w_rec_i32}xi32>)")
        e("      %w_b = index.mul %ws, %w_rec_b : index")
        e("      %w_i32 = index.cast %w_b : index to i32")
        e("      %as_next = scf.for %as = [%c0 to %half_mp step %c1](%aslot = %as_k : index) -> (index) {")
        e("        %as2 = index.mul %as, %c2 : index")
        e("        %m_own = index.add %as2, %ns_par : index")
        e("        %m_nbr = index.add %as2, %ns_other : index")
        e("        %c_own_b = index.mul %m_own, %c_st_b : index")
        e("        %c_own_i32 = index.cast %c_own_b : index to i32")
        e("        %c_nbr_b = index.mul %m_nbr, %c_st_b : index")
        e("        %c_nbr_i32 = index.cast %c_nbr_b : index to i32")
        e(f"        %ar, %av = channel.acquire %a_own_ch : channel<{ta}> -> (read<{ta}>, view<{a_rec_i32}xi32>)")
        e("        %a_b = index.mul %aslot, %a_rec_b : index")
        e("        %a_i32 = index.cast %a_b : index to i32")
        e(f"        func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
        e(f"        low.invoke @{pfx}_mma_2row(%a_own_buf, %a_nbr_buf, %a_i32, %w_buf, %w_i32, %c_buf, %c_own_i32, %c_nbr_i32, %zf) : (buffer, buffer, i32, buffer, i32, buffer, i32, i32, i32)")
        e(f"        func.call @{pfx}_ns_sync(%ns_tx, %ns_rx) : (channel<tile<1xi32>>, channel<tile<1xi32>>)")
        e(f"        channel.release %ar : read<{ta}>")
        e("        %anm = index.sub %c1, %aslot : index")
        e("        scf.yield %anm : index")
        e("      }")
        e(f"      channel.release %wr : read<{tw}>")
        e("      %wnm = index.sub %c1, %ws : index")
        e("      scf.yield %wnm, %as_next : index, index")
        e("    }")
        ws_yield, as_yield = "%ws_end", "%as_end"
        e(f"    channel.publish %cw : write<{tc_own}>")
        e(f"    scf.yield {ws_yield}, {as_yield} : index, index")
        e("  }")
        e("  func.return")
        e("}")
        e("")
    else:
        emit_worker(f"{pfx}_worker_owner", True)
        emit_worker(f"{pfx}_worker_peer", False)

    e(f"pipeline.def<kernel> public retain target(@{arr_sym}) @{symbol}() run(%a_arg: buffer, %w_arg: buffer, %o_arg: buffer) {{")
    e("  %a_u, %w_u, %o_u = buffer.assume.noalias %a_arg, %w_arg, %o_arg : buffer, buffer, buffer")
    e("  %a_d, %w_d, %o_d = buffer.assume.alignment %a_u, %w_u, %o_u {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %orig = index.constant 0 : offset")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e("  %c2 = index.constant 2 : index")
    e(f"  %c_mt_recs = index.constant {a_mt_recs} : index")
    e(f"  %mt_a_sz = index.constant {a_mt_bytes} : offset")
    e(f"  %mt_w_sz = index.constant {2 * w_rec_bytes} : offset")
    e(f"  %a2_sz = index.constant {2 * a_rec_bytes} : offset")
    e(f"  %c16k_sz = index.constant {c_tile_bytes} : offset")
    e(f"  %w2_sz = index.constant {2 * w_rec_bytes} : offset")
    e(f"  %o1_sz = index.constant {peer_slots * out_chunk_bytes} : offset")
    e("  %s1_sz = index.constant 4 : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_ab_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %mt_a_sz : buffer")
        e(f"  %mt_av_{col} = buffer.view %mt_ab_{col}[%orig] : buffer -> view<{a_mt_recs}x{a_rec_i32}xi32>")
        e(f"  %mt_ac_{col} = channel.bind<fifo> %mt_av_{col}, %c_mt_recs : view<{a_mt_recs}x{a_rec_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mt_wb_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %mt_w_sz : buffer")
        e(f"  %mt_wv_{col} = buffer.view %mt_wb_{col}[%orig] : buffer -> view<2x{w_rec_i32}xi32>")
        e(f"  %mt_wc_{col} = channel.bind<fifo> %mt_wv_{col}, %c2 : view<2x{w_rec_i32}xi32>, index -> channel<{tw}>")
        if use_ert:
            for r in range(4):
                e(f"  %mt_cb_{col}_{r} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %c16k_sz : buffer")
                e(f"  %mt_cv_{col}_{r} = buffer.view %mt_cb_{col}_{r}[%orig] : buffer -> view<1x{c_tile_i32}xi32>")
                e(f"  %mt_cc_{col}_{r} = channel.bind<fifo> %mt_cv_{col}_{r}, %c1 : view<1x{c_tile_i32}xi32>, index -> channel<{tc_own}>")

    # Core SRAM allocation order: A2 (Bank 0: 0..9215), C_bf16 (9216..25599),
    # W2 (Banks 1..3: 25600..62463) -> zero A/W 16 KB bank conflicts during MMA!
    for col in range(8):
        for r in range(4):
            e(f"  %cp_{col}_{r} = pipeline.memory<workgroup>[{col}, {r + 2}] : pool")
            e(f"  %ab_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %a2_sz : buffer")
            e(f"  %av_{col}_{r} = buffer.view %ab_{col}_{r}[%orig] : buffer -> view<2x{a_rec_i32}xi32>")
            e(f"  %ac_{col}_{r} = channel.bind<fifo> %av_{col}_{r}, %c2 : view<2x{a_rec_i32}xi32>, index -> channel<{ta}>")
            e(f"  %cb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %c16k_sz : buffer")
            if use_ert or (mode in ("down", "proj") and r in (0, 2)):
                e(f"  %cv_{col}_{r} = buffer.view %cb_{col}_{r}[%orig] : buffer -> view<1x{c_tile_i32}xi32>")
                e(f"  %cc_{col}_{r} = channel.bind<fifo> %cv_{col}_{r}, %c1 : view<1x{c_tile_i32}xi32>, index -> channel<{tc_own}>")
            e(f"  %wb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %w2_sz : buffer")
            e(f"  %wv_{col}_{r} = buffer.view %wb_{col}_{r}[%orig] : buffer -> view<2x{w_rec_i32}xi32>")
            e(f"  %wc_{col}_{r} = channel.bind<fifo> %wv_{col}_{r}, %c2 : view<2x{w_rec_i32}xi32>, index -> channel<{tw}>")
            if not use_ert:
                if mode == "swiglu":
                    own_p = f"%cp_{col}_{(r // 2) * 2}"
                    for k in (0, 1):
                        e(f"  %ob{k}_{col}_{r} = buffer.alloca<workgroup> pool({own_p}) align(64) %o1_sz : buffer")
                        e(f"  %ov{k}_{col}_{r} = buffer.view %ob{k}_{col}_{r}[%orig] : buffer -> view<1x{out_chunk_i32}xi32>")
                        e(f"  %oc{k}_{col}_{r} = channel.bind<fifo> %ov{k}_{col}_{r}, %c1 : view<1x{out_chunk_i32}xi32>, index -> channel<{to}>")
                elif r in (1, 3):
                    e(f"  %ob_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{(r // 2) * 2}) align(64) %o1_sz : buffer")
                    e(f"  %ov_{col}_{r} = buffer.view %ob_{col}_{r}[%orig] : buffer -> view<{peer_slots}x{out_chunk_i32}xi32>")
                    slot_c = "%c2" if peer_slots == 2 else "%c1"
                    e(f"  %oc_{col}_{r} = channel.bind<fifo> %ov_{col}_{r}, {slot_c} : view<{peer_slots}x{out_chunk_i32}xi32>, index -> channel<{to}>")
            e(f"  %sb_{col}_{r} = buffer.alloca<workgroup> pool(%cp_{col}_{r}) align(64) %s1_sz : buffer")
            e(f"  %sv_{col}_{r} = buffer.view %sb_{col}_{r}[%orig] : buffer -> view<1x1xi32>")
            e(f"  %sc_{col}_{r} = channel.bind<fifo> %sv_{col}_{r}, %c1 : view<1x1xi32>, index -> channel<tile<1xi32>>")

    for g in range(4):
        ce, co = 2 * g, 2 * g + 1
        e(f"  %ao_{ce} = index.constant {(ce * a_m_batches + a_batch_offset) * n_batches * a_mt_bytes} : offset")
        e(f"  %ao_{co} = index.constant {(co * a_m_batches + a_batch_offset) * n_batches * a_mt_bytes} : offset")
        e(f"  pipeline.strand workers([{ce}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_a_ingress(%a_d, %ao_{ce}, %mt_ac_{ce}) : (buffer, offset, channel<{ta}>) }}")
        e(f"  pipeline.strand workers([{co}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_a_ingress(%a_d, %ao_{co}, %mt_ac_{co}) : (buffer, offset, channel<{ta}>) }}")
        e(f"  pipeline.strand workers([{ce}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_a_replay(%mt_ac_{ce}, %ac_{ce}_0, %ac_{ce}_2, %ac_{co}_0, %ac_{co}_2) : (channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>) }}")
        e(f"  pipeline.strand workers([{co}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_a_replay(%mt_ac_{co}, %ac_{ce}_1, %ac_{ce}_3, %ac_{co}_1, %ac_{co}_3) : (channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>, channel<{ta}>) }}")

    for ns in range(8):
        col_off = ns // 4
        r = ns % 4
        e(f"  %wo_{ns} = index.constant {ns * w_recs_per_ns * w_rec_bytes} : offset")
        e(f"  pipeline.strand workers([{ns}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_w_ingress(%w_d, %wo_{ns}, %mt_wc_{ns}) : (buffer, offset, channel<{tw}>) }}")
        t0, t1, t2, t3 = f"%wc_{0 + col_off}_{r}", f"%wc_{2 + col_off}_{r}", f"%wc_{4 + col_off}_{r}", f"%wc_{6 + col_off}_{r}"
        e(f"  pipeline.strand workers([{ns}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_w_dist4(%mt_wc_{ns}, {t0}, {t1}, {t2}, {t3}) : (channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>) }}")

    if use_ert:
        for col in range(8):
            for r in range(4):
                e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_c_fwd1(%cc_{col}_{r}, %mt_cc_{col}_{r}) : (channel<{tc_own}>, channel<{tc_own}>) }}")
        eg_args = ["%o_d"] + [f"%mt_cc_{col}_{r}" for col in range(8) for r in range(4)]
        eg_tys = ["buffer"] + [f"channel<{tc_own}>" for _ in range(32)]
        e(f"  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {{ func.call @{pfx}_ert_egress({', '.join(eg_args)}) : ({', '.join(eg_tys)}) }}")
        for col in range(8):
            for r in range(4):
                nbr = r ^ 1
                par = "%c0" if (r % 2 == 0) else "%c1"
                e(
                    f"  pipeline.strand workers([{col}, {r + 2}], [1, 1], [1, 1]) {{ "
                    f"func.call @{pfx}_worker(%ac_{col}_{r}, %ab_{col}_{r}, %ab_{col}_{nbr}, "
                    f"%wc_{col}_{r}, %wb_{col}_{r}, %sc_{col}_{r}, %sc_{col}_{nbr}, {par}, "
                    f"%cb_{col}_{r}, %cc_{col}_{r}) : "
                    f"(channel<{ta}>, buffer, buffer, channel<{tw}>, buffer, "
                    f"channel<tile<1xi32>>, channel<tile<1xi32>>, index, buffer, channel<{tc_own}>) }}"
                )
    else:
        for col in range(8):
            g = col // 2
            for r in range(4):
                nbr = r ^ 1
                par = "%c0" if (r % 2 == 0) else "%c1"
                if r in (0, 2):
                    if mode == "swiglu":
                        ns_own = (col % 2) * 4 + r
                        if h_tk512:
                            h_even = c_byte_offset + ((2 * g * h_m_batches + h_batch_offset) * (n_panels // 2) * 64 + ns_own) * out_chunk_bytes
                        else:
                            h_even = c_byte_offset + ((2 * g * h_m_batches + h_batch_offset) * n_panels * 32 + ns_own) * out_chunk_bytes
                        e(f"  %ho_{col}_{r} = index.constant {h_even} : offset")
                        e(
                            f"  pipeline.strand workers([{col}, {r + 2}], [1, 1], [1, 1]) {{ "
                            f"func.call @{pfx}_worker_owner(%ac_{col}_{r}, %ab_{col}_{r}, %ab_{col}_{nbr}, "
                            f"%wc_{col}_{r}, %wb_{col}_{r}, %sc_{col}_{r}, %sc_{col}_{nbr}, {par}, "
                            f"%cb_{col}_{r}, %oc0_{col}_{r}, %oc1_{col}_{r}, %oc0_{col}_{nbr}, %oc1_{col}_{nbr}, "
                            f"%o_d, %ho_{col}_{r}) : "
                            f"(channel<{ta}>, buffer, buffer, channel<{tw}>, buffer, "
                            f"channel<tile<1xi32>>, channel<tile<1xi32>>, index, buffer, "
                            f"channel<{to}>, channel<{to}>, channel<{to}>, channel<{to}>, buffer, offset) }}"
                        )
                    else:
                        o0 = c_byte_offset + ((col * 4 + r) * c_m_batches + c_batch_offset) * n_batches * n_panels * c_tile_bytes
                        o1 = c_byte_offset + ((col * 4 + nbr) * c_m_batches + c_batch_offset) * n_batches * n_panels * c_tile_bytes
                        e(f"  %oo_{col}_{r} = index.constant {o0} : offset")
                        e(f"  %oo_{col}_{nbr} = index.constant {o1} : offset")
                        e(
                            f"  pipeline.strand workers([{col}, {r + 2}], [1, 1], [1, 1]) {{ "
                            f"func.call @{pfx}_worker_owner(%ac_{col}_{r}, %ab_{col}_{r}, %ab_{col}_{nbr}, "
                            f"%wc_{col}_{r}, %wb_{col}_{r}, %sc_{col}_{r}, %sc_{col}_{nbr}, {par}, "
                            f"%cb_{col}_{r}, %cc_{col}_{r}, %oc_{col}_{nbr}, %o_d, %oo_{col}_{r}, %oo_{col}_{nbr}) : "
                            f"(channel<{ta}>, buffer, buffer, channel<{tw}>, buffer, "
                            f"channel<tile<1xi32>>, channel<tile<1xi32>>, index, buffer, "
                            f"channel<{tc_own}>, channel<{to}>, buffer, offset, offset) }}"
                        )
                else:
                    if mode == "swiglu":
                        e(
                            f"  pipeline.strand workers([{col}, {r + 2}], [1, 1], [1, 1]) {{ "
                            f"func.call @{pfx}_worker_peer(%ac_{col}_{r}, %ab_{col}_{r}, %ab_{col}_{nbr}, "
                            f"%wc_{col}_{r}, %wb_{col}_{r}, %sc_{col}_{r}, %sc_{col}_{nbr}, {par}, "
                            f"%cb_{col}_{r}, %oc0_{col}_{r}, %oc1_{col}_{r}) : "
                            f"(channel<{ta}>, buffer, buffer, channel<{tw}>, buffer, "
                            f"channel<tile<1xi32>>, channel<tile<1xi32>>, index, buffer, "
                            f"channel<{to}>, channel<{to}>) }}"
                        )
                    else:
                        e(
                            f"  pipeline.strand workers([{col}, {r + 2}], [1, 1], [1, 1]) {{ "
                            f"func.call @{pfx}_worker_peer(%ac_{col}_{r}, %ab_{col}_{r}, %ab_{col}_{nbr}, "
                            f"%wc_{col}_{r}, %wb_{col}_{r}, %sc_{col}_{r}, %sc_{col}_{nbr}, {par}, "
                            f"%cb_{col}_{r}, %oc_{col}_{r}) : "
                            f"(channel<{ta}>, buffer, buffer, channel<{tw}>, buffer, "
                            f"channel<tile<1xi32>>, channel<tile<1xi32>>, index, buffer, channel<{to}>) }}"
                        )

    e("}")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate 32-core AIE2P NPU FFN Loom kernels.")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--H", type=int, default=5120)
    ap.add_argument("--I-npu", type=int, default=9216)
    ap.add_argument("--I-npu-attn", type=int, default=10240)
    ap.add_argument("--P1-N", type=int, default=6144)
    ap.add_argument("--QKV-N", type=int, default=5120)
    ap.add_argument("--ATTN-N", type=int, default=9216)
    ap.add_argument("--down-c-offset", type=int, default=309592064)
    ap.add_argument("--dn-out-offset", type=int, default=267649024)
    ap.add_argument("--qkv-c-offset", type=int, default=376700928)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sw_q0 = emit_npu_gemm_module(
        symbol="npu_ffn_swiglu_512_q0",
        mode="swiglu", M=512, K=args.H, N=args.I_npu, tk=256,
        m_batches=1, a_m_batches=4, a_batch_offset=0, h_m_batches=4, h_batch_offset=0,
        ert_egress=False, h_tk512=True,
    )
    sw_q1 = emit_npu_gemm_module(
        symbol="npu_ffn_swiglu_512_q1",
        mode="swiglu", M=512, K=args.H, N=args.I_npu, tk=256,
        m_batches=1, a_m_batches=4, a_batch_offset=1, h_m_batches=4, h_batch_offset=1,
        ert_egress=False, h_tk512=True,
    )
    sw_hi = emit_npu_gemm_module(
        symbol="npu_ffn_swiglu_1024_hi",
        mode="swiglu", M=1024, K=args.H, N=args.I_npu, tk=256,
        m_batches=2, a_m_batches=4, a_batch_offset=2, h_m_batches=4, h_batch_offset=2,
        ert_egress=False, h_tk512=True,
    )
    dn = emit_npu_gemm_module(
        symbol="npu_ffn_down_2048",
        mode="down", M=2048, K=args.I_npu, N=args.H, tk=512,
        c_byte_offset=args.dn_out_offset, m_batches=4, a_m_batches=4, a_batch_offset=0,
        c_m_batches=4, c_batch_offset=0, ert_egress=True,
    )
    sw_a_q0 = emit_npu_gemm_module(
        symbol="npu_ffn_swiglu_attn_512_q0",
        mode="swiglu", M=512, K=args.H, N=args.I_npu_attn, tk=256,
        m_batches=1, a_m_batches=4, a_batch_offset=0, h_m_batches=4, h_batch_offset=0,
        ert_egress=False, h_tk512=True,
    )
    sw_a_q1 = emit_npu_gemm_module(
        symbol="npu_ffn_swiglu_attn_512_q1",
        mode="swiglu", M=512, K=args.H, N=args.I_npu_attn, tk=256,
        m_batches=1, a_m_batches=4, a_batch_offset=1, h_m_batches=4, h_batch_offset=1,
        ert_egress=False, h_tk512=True,
    )
    sw_a_hi = emit_npu_gemm_module(
        symbol="npu_ffn_swiglu_attn_1024_hi",
        mode="swiglu", M=1024, K=args.H, N=args.I_npu_attn, tk=256,
        m_batches=2, a_m_batches=4, a_batch_offset=2, h_m_batches=4, h_batch_offset=2,
        ert_egress=False, h_tk512=True,
    )
    dn_a = emit_npu_gemm_module(
        symbol="npu_ffn_down_attn_2048",
        mode="down", M=2048, K=args.I_npu_attn, N=args.H, tk=512,
        c_byte_offset=args.dn_out_offset, m_batches=4, a_m_batches=4, a_batch_offset=0,
        c_m_batches=4, c_batch_offset=0, ert_egress=True,
    )
    p1 = emit_npu_gemm_module(
        symbol=f"npu_proj_2048_{args.P1_N}",
        mode="proj", M=2048, K=args.H, N=args.P1_N, tk=512,
        c_byte_offset=args.down_c_offset, m_batches=4, a_m_batches=4, a_batch_offset=0,
        c_m_batches=4, c_batch_offset=0, ert_egress=True,
    )
    p1_q0 = emit_npu_gemm_module(
        symbol=f"npu_proj_512_{args.P1_N}_q0",
        mode="proj", M=512, K=args.H, N=args.P1_N, tk=512,
        c_byte_offset=args.down_c_offset, m_batches=1, a_m_batches=4, a_batch_offset=0,
        c_m_batches=4, c_batch_offset=0, ert_egress=True,
    )
    p1_hi = emit_npu_gemm_module(
        symbol=f"npu_proj_1536_{args.P1_N}_hi",
        mode="proj", M=1536, K=args.H, N=args.P1_N, tk=512,
        c_byte_offset=args.down_c_offset, m_batches=3, a_m_batches=4, a_batch_offset=1,
        c_m_batches=4, c_batch_offset=1, ert_egress=True,
    )
    p1_attn_q0 = emit_npu_gemm_module(
        symbol=f"npu_proj_512_{args.ATTN_N}_q0",
        mode="proj", M=512, K=args.H, N=args.ATTN_N, tk=512,
        c_byte_offset=args.down_c_offset, m_batches=1, a_m_batches=4, a_batch_offset=0,
        c_m_batches=4, c_batch_offset=0, ert_egress=True,
    )
    p1_attn_hi = emit_npu_gemm_module(
        symbol=f"npu_proj_1536_{args.ATTN_N}_hi",
        mode="proj", M=1536, K=args.H, N=args.ATTN_N, tk=512,
        c_byte_offset=args.down_c_offset, m_batches=3, a_m_batches=4, a_batch_offset=1,
        c_m_batches=4, c_batch_offset=1, ert_egress=True,
    )
    qkv = emit_npu_gemm_module(
        symbol=f"npu_proj_2048_{args.QKV_N}",
        mode="proj", M=2048, K=args.H, N=args.QKV_N, tk=512,
        c_byte_offset=args.qkv_c_offset, m_batches=4, a_m_batches=4, a_batch_offset=0,
        c_m_batches=4, c_batch_offset=0, ert_egress=True,
    )
    outs = [
        ("npu_ffn_swiglu_512_q0.loom", sw_q0),
        ("npu_ffn_swiglu_512_q1.loom", sw_q1),
        ("npu_ffn_swiglu_1024_hi.loom", sw_hi),
        ("npu_ffn_down_2048.loom", dn),
        ("npu_ffn_swiglu_attn_512_q0.loom", sw_a_q0),
        ("npu_ffn_swiglu_attn_512_q1.loom", sw_a_q1),
        ("npu_ffn_swiglu_attn_1024_hi.loom", sw_a_hi),
        ("npu_ffn_down_attn_2048.loom", dn_a),
        (f"npu_proj_2048_{args.P1_N}.loom", p1),
        (f"npu_proj_512_{args.P1_N}_q0.loom", p1_q0),
        (f"npu_proj_1536_{args.P1_N}_hi.loom", p1_hi),
        (f"npu_proj_512_{args.ATTN_N}_q0.loom", p1_attn_q0),
        (f"npu_proj_1536_{args.ATTN_N}_hi.loom", p1_attn_hi),
        (f"npu_proj_2048_{args.QKV_N}.loom", qkv),
    ]
    for fname, content in outs:
        (args.out_dir / fname).write_text(content)
        print(f"Generated {args.out_dir}/{fname} ({len(content)} B)")


if __name__ == "__main__":
    main()
