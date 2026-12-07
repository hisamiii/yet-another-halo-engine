#!/usr/bin/env python3
"""Generate state-stationary chunked (WY-form, C=32, F16 WMMA) Gated DeltaNet span kernels.

Pure upstream Loom 0.3 (gfx11-generic, Wave32, zero experimental compiler flags).
1 workgroup per value head (48 WGs/span), 288 threads (9 wave32s):
  - Waves 0..7 (row waves): own 16 value rows each across all 128 keys; state S^T lives in
    8 f32 accumulator tiles (registers), repacked in-register via vector.fragment.repack<rhs>.
  - Wave 8 (solver wave): runs 1 chunk ahead, computing T2 (in Phase 2) and gates + KK^T
    (in Phase 5) overlapped with row-wave WMMAs.
  - All 3 workgroup barriers per chunk sit outside wave-role branches (workgroup-uniform).
"""
from __future__ import annotations

import pathlib
import sys

C = 32
THREADS = 288
V8 = "vector<8xf32>"
V4 = "vector<4xf32>"
V16H = "vector<16xf16>"
V8H = "vector<8xf16>"
TPRE = 1

# LDS pool layout (bytes): total = 59,776 B <= 65,536 B
KQ = 0
KT = KQ + 64 * 136 * 2      # 17408
VL = KT + 136 * 40 * 2      # 28288
AF = VL + 32 * 136 * 2      # 36992
PP = AF + 32 * 36 * 4       # 41600
T2 = PP + 32 * 40 * 2       # 44160
GA = T2 + 64 * 40 * 2       # 49280
OS = GA + 18 * 32 * 4       # 51584
POOL = OS + 256 * 16 * 2    # 59776
assert POOL <= 65536


def emit_kernel(L: list[str], export_name: str, out_f16: bool) -> None:
    e = L.append
    e(f'kernel.def target(@qwen38_gdn_chunk_w32) export("{export_name}") @{export_name}(%span_capacity: index) {{')
    e("  %groups = func.call pure @qwen38_gdn_chunk_workgroups(%span_capacity) : (index) -> (index)")
    e(f"  %threads = index.constant {THREADS} : index")
    e("  %unit = index.constant 1 : index")
    e("  kernel.launch.config workgroups(%groups, %unit, %unit) workgroup_size(%threads, %unit, %unit) : index")
    e("} launch(%epoch: buffer, %rows: buffer, %layer_origin: offset, %qkv_arg: buffer, %norm_arg: buffer, %alpha_arg: buffer, %beta_arg: buffer, %a_arg: buffer, %bias_arg: buffer, %state_arg: buffer, %output_arg: buffer) {")
    e("  %qkv_na, %norm_na, %alpha_na, %beta_na, %a_na, %bias_na, %st_na, %out_na = buffer.assume.noalias %qkv_arg, %norm_arg, %alpha_arg, %beta_arg, %a_arg, %bias_arg, %state_arg, %output_arg : buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer")
    e("  %base = index.constant 0 : offset")
    for v in (0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 31, 32, 48, 64, 128, 255, 2048, 4096):
        e(f"  %c{v} = index.constant {v} : index")
    e("  %qkv_row_bytes = index.constant 20480 : offset")
    e("  %gate_row_bytes = index.constant 192 : offset")
    e(f"  %output_row_bytes = index.constant {12288 if out_f16 else 24576} : offset")
    e("  %zero = scalar.constant 0.0 : f32")
    e("  %one = scalar.constant 1.0 : f32")
    e("  %zh = scalar.constant 0.0 : f16")
    if out_f16:
        e("  %dno16_scale = scalar.constant 256.0 : f32")
        e("  %o16_hi = scalar.constant 65504.0 : f32")
        e("  %o16_lo = scalar.constant -65504.0 : f32")
    e("  %log2e = scalar.constant 1.4426950408889634 : f32")
    e("  %lgmin = scalar.constant -100.0 : f32")
    e("  %c31i = scalar.constant 31 : i32")
    e("  %ssx16 = scalar.constant 16 : i32")
    e("  %ssx32 = scalar.constant 32 : i32")
    e(f"  %zeros8 = vector.splatf 0.0 : {V8}")
    e("  %m = index.constant 16 : index")
    e("  %n = index.constant 16 : index")
    e("  %k = index.constant 16 : index")
    e(f"  %zs = vector.fragment<init> %zeros8 shape [%m, %n] : {V8}")
    e("  %a_view = buffer.view %a_na[%base] : buffer -> view<48xf32>")
    e("  %bias_view = buffer.view %bias_na[%base] : buffer -> view<48xf32>")
    e(f"  %pool_bytes = index.constant {POOL} : offset")
    e("  %pool = buffer.alloca<workgroup> align(16) %pool_bytes : buffer")

    def region(name: str, off: int) -> str:
        e(f"  %{name}_o = index.constant {off} : offset")
        return f"%{name}_o"

    def lay(name: str, pitch: int) -> str:
        e(f"  %{name}_lay = encoding.layout.strided [1, {pitch}] : encoding<layout>")
        return f"%{name}_lay"

    o = region("kr", KQ)
    e(f"  %kq_l = buffer.view %pool[{o}] : buffer -> view<64x136xf16>")
    l_ = lay("kr", 136)
    e(f"  %kr_r = buffer.view %pool[{o}] : buffer -> view<128x32xf16, {l_}>")
    o = region("kt", KT)
    e(f"  %kt_w = buffer.view %pool[{o}] : buffer -> view<136x40xf16>")
    o = region("vl", VL)
    e(f"  %vl_w = buffer.view %pool[{o}] : buffer -> view<32x136xf16>")
    o = region("af", AF)
    e(f"  %a_v = buffer.view %pool[{o}] : buffer -> view<32x36xf32>")
    o = region("pp", PP)
    e(f"  %p_v = buffer.view %pool[{o}] : buffer -> view<32x40xf16>")
    o = region("t2", T2)
    e(f"  %t2_v = buffer.view %pool[{o}] : buffer -> view<64x40xf16>")
    o = region("ga", GA)
    e(f"  %ga = buffer.view %pool[{o}] : buffer -> view<18x32xf32>")
    o = region("os", OS)
    e(f"  %os_v = buffer.view %pool[{o}] : buffer -> view<256x16xf16>")
    for i, nm in enumerate(("LG", "G2", "BETA", "BG", "GC", "GG")):
        e(f"  %ga{nm} = index.constant {i} : index")

    e("  %tid0 = kernel.workitem.id<x> : index")
    e("  %tid = index.assume %tid0 [range(%tid0, 0, 287)] : index")
    e("  %sg0 = kernel.subgroup.id : index")
    e("  %sg = index.assume %sg0 [range(%sg0, 0, 8)] : index")
    e("  %lane = index.rem %tid, %c32 : index")
    e("  %sub = index.rem %lane, %c16 : index")
    e("  %half = index.div %lane, %c16 : index")
    e("  %issv = index.cmp eq, %sg, %c8 : index")
    e("  %sgc = index.min %sg, %c7 : index")
    e("  %row0 = index.mul %sgc, %c16 : index")
    e("  %row = index.add %row0, %sub : index")
    e("  %shi = index.cmp eq, %half, %c1 : index")
    e("  %sb8h = index.mul %half, %c8 : index")

    e("  %tidc = index.min %tid, %c255 : index")
    e("  %lt = index.div %tidc, %c8 : index")
    e("  %seg8 = index.rem %tidc, %c8 : index")
    e("  %dseg = index.mul %seg8, %c16 : index")
    e("  %qrow = index.add %lt, %c32 : index")
    e("  %kseg = index.add %dseg, %seg8 : index")

    e("  %os_w = index.mul %sgc, %c32 : index")
    e("  %os_lr = index.div %lane, %c2 : index")
    e("  %os_lp = index.rem %lane, %c2 : index")
    e("  %os_lc = index.mul %os_lp, %c8 : index")

    e("  %first_work = kernel.workgroup.id<x> : index")
    e("  %work_stride = kernel.workgroup.count<x> : index")
    e("  %span_count = func.call readonly @qwen38_span_count(%epoch) : (buffer) -> (index)")
    e("  %first_span = index.div %first_work, %c48 : index")
    e("  %first_head = index.rem %first_work, %c48 : index")
    e("  %stride_spans = index.div %work_stride, %c48 : index")
    e("  %stride_heads = index.rem %work_stride, %c48 : index")
    e("  %term_span, %term_head = scf.while(%span_before = %first_span : index, %head_before = %first_head : index) -> (index, index) {")
    e("    %active = index.cmp ult, %span_before, %span_count : index")
    e("    scf.condition %active, %span_before, %head_before : i1, index, index")
    e("  } do(%span: index, %within_span: index) {")
    S = "    "
    e(f"{S}%h = index.assume %within_span [range(%within_span, 0, 47)] : index")
    e(f"{S}%control_origin, %token_begin, %span_row = func.call @qwen38_span_binding(%epoch, %span) : (buffer, index) -> (offset, index, index)")
    e(f"{S}%state_origin, %next_state_origin, %first_advance = func.call @qwen38_row_gdn_binding(%epoch, %control_origin, %rows, %span_row, %layer_origin) : (buffer, offset, buffer, index, offset) -> (offset, offset, i1)")
    e(f"{S}%reader_origin = scf.select %first_advance, %state_origin, %next_state_origin : offset")
    e(f"{S}%ctrl_view = buffer.view %epoch[%control_origin] : buffer -> view<1xi32>")
    e(f"{S}%live_i32 = view.load %ctrl_view[%c0] : view<1xi32> -> i32")
    e(f"{S}%live_val = index.cast %live_i32 : i32 to index")
    e(f"{S}%live = index.assume %live_val [range(%live_val, 1, 2048)] : index")
    e(f"{S}%nchunks = index.div %live, %c32 : index")
    e(f"{S}%has_chunks = index.cmp ugt, %nchunks, %c0 : index")
    e(f"{S}scf.if %has_chunks {{")
    B = "      "
    e(f"{B}%qkv_origin = index.scale %token_begin, %qkv_row_bytes : index, offset -> offset")
    e(f"{B}%gate_origin = index.scale %token_begin, %gate_row_bytes : index, offset -> offset")
    e(f"{B}%out_origin = index.scale %token_begin, %output_row_bytes : index, offset -> offset")
    e(f"{B}%qkv_view = buffer.view %qkv_na[%qkv_origin] : buffer -> view<[%live]x10240xf16>")
    e(f"{B}%alpha_view = buffer.view %alpha_na[%gate_origin] : buffer -> view<[%live]x48xf32>")
    e(f"{B}%beta_view = buffer.view %beta_na[%gate_origin] : buffer -> view<[%live]x48xf32>")
    out_elem = "f16" if out_f16 else "f32"
    e(f"{B}%out_view = buffer.view %out_na[%out_origin] : buffer -> view<[%live]x6144x{out_elem}>")
    e(f"{B}%state_in_view = buffer.view %st_na[%reader_origin] : buffer -> view<48x128x128xf32>")
    e(f"{B}%state_out_view = buffer.view %st_na[%next_state_origin] : buffer -> view<48x128x128xf32>")
    e(f"{B}%decay_weight = view.load %a_view[%h] : view<48xf32> -> f32")
    e(f"{B}%decay_bias = view.load %bias_view[%h] : view<48xf32> -> f32")
    e(f"{B}%kh = func.call @qwen38_gdn_key_head_for_value_head(%h) : (index) -> (index)")
    e(f"{B}%q_rel = index.mul %kh, %c128 : index")
    e(f"{B}%k_rel = index.add %c2048, %q_rel : index")
    e(f"{B}%o_rel = index.mul %h, %c128 : index")
    e(f"{B}%v_rel = index.add %c4096, %o_rel : index")
    e(f"{B}%orow = index.add %o_rel, %row : index")
    e(f"{B}%os_g0 = index.add %o_rel, %row0 : index")
    e(f"{B}%os_gc = index.add %os_g0, %os_lc : index")
    e(f"{B}%lastc = index.sub %nchunks, %c1 : index")

    def swap_halves(ind: str, p: str, send: list[str]) -> list[str]:
        e(f"{ind}%{p}s4 = vector.from_elements {', '.join(send)} : {V4}")
        e(f"{ind}%{p}p4, %{p}pv = kernel.subgroup.shuffle<xor> %{p}s4, %ssx16, %ssx32 : {V4}, i32, i32")
        out = []
        for k in range(4):
            e(f"{ind}%{p}p{k} = vector.extract %{p}p4[{k}] : {V4} -> f32")
            out.append(f"%{p}p{k}")
        return out

    def repack(ind: str, src: str, nm: str) -> str:
        els = []
        for i in range(8):
            e(f"{ind}%{nm}f{i} = vector.extract {src}[{i}] : {V8} -> f32")
            e(f"{ind}%{nm}e{i} = scalar.fptrunc %{nm}f{i} : f32 to f16")
            els += [f"%{nm}e{i}", "%zh"]
        e(f"{ind}%{nm}w = vector.from_elements {', '.join(els)} : {V16H}")
        e(f"{ind}%{nm}r = vector.fragment<result> %{nm}w shape [%m, %n] : {V16H}")
        e(f"{ind}%{nm} = vector.fragment.repack<rhs> %{nm}r shape [%k, %n] : {V16H} -> {V16H}")
        return f"%{nm}"

    # ---- Initial state load (row waves only) ----
    st_res = ", ".join(f"%si{j}" for j in range(8))
    st_types = ", ".join([V8] * 8)
    e(f"{B}{st_res} = scf.if %issv -> ({st_types}) {{")
    e(f"{B}  scf.yield {', '.join(['%zeros8'] * 8)} : {st_types}")
    e(f"{B}}} else {{")
    st_in = []
    for j in range(8):
        e(f"{B}  %sq{j}c = index.constant {16 * j} : index")
        e(f"{B}  %sq{j}a = index.add %sq{j}c, %sb8h : index")
        e(f"{B}  %sq{j}b = index.add %sq{j}a, %c4 : index")
        lv = []
        for hlf in ("a", "b"):
            e(f"{B}  %sl{j}{hlf} = vector.load %state_in_view[%h, %row, %sq{j}{hlf}] : view<48x128x128xf32> -> {V4}")
            for k in range(4):
                e(f"{B}  %sl{j}{hlf}{k} = vector.extract %sl{j}{hlf}[{k}] : {V4} -> f32")
                lv.append(f"%sl{j}{hlf}{k}")
        send = []
        for k in range(4):
            e(f"{B}  %ss{j}_{k} = scf.select %shi, {lv[2 * k]}, {lv[2 * k + 1]} : f32")
            send.append(f"%ss{j}_{k}")
        pk = swap_halves(B + "  ", f"si{j}", send)
        els = [None] * 8
        for k in range(4):
            e(f"{B}  %sv{j}_{k} = scf.select %shi, {pk[k]}, {lv[2 * k]} : f32")
            e(f"{B}  %sv{j}_{4 + k} = scf.select %shi, {lv[2 * k + 1]}, {pk[k]} : f32")
            els[k], els[4 + k] = f"%sv{j}_{k}", f"%sv{j}_{4 + k}"
        e(f"{B}  %sil{j} = vector.from_elements {', '.join(els)} : {V8}")
        st_in.append(f"%sil{j}")
    e(f"{B}  scf.yield {', '.join(st_in)} : {st_types}")
    e(f"{B}}}")

    def emit_gates(v: str, ind: str, cidx: str, gb: str) -> str:
        e(f"{ind}{v}t0 = index.mul {cidx}, %c32 : index")
        e(f"{ind}{v}abt0 = index.add {v}t0, %lane : index")
        e(f"{ind}{v}abt = index.assume {v}abt0 [lt({v}abt0, %live)] : index")
        e(f"{ind}{v}al = view.load %alpha_view[{v}abt, %h] : view<[%live]x48xf32> -> f32")
        e(f"{ind}{v}be = view.load %beta_view[{v}abt, %h] : view<[%live]x48xf32> -> f32")
        e(f"{ind}{v}al_b = scalar.addf {v}al, %decay_bias : f32")
        e(f"{ind}{v}al_p = scalar.softplusf<afn> {v}al_b : f32")
        e(f"{ind}{v}al_ln = scalar.mulf {v}al_p, %decay_weight : f32")
        e(f"{ind}{v}lg0 = scalar.mulf {v}al_ln, %log2e : f32")
        e(f"{ind}{v}lg = scalar.maxnumf {v}lg0, %lgmin : f32")
        e(f"{ind}{v}beta = scalar.logisticf<afn> {v}be : f32")
        e(f"{ind}{v}g2 = kernel.subgroup.scan<addf> {v}lg {{mode = inclusive, direction = forward}} : f32")
        e(f"{ind}{v}gtot = kernel.subgroup.broadcast {v}g2 from %c31i : f32, i32")
        e(f"{ind}{v}gg = scalar.exp2f<afn> {v}g2 : f32")
        e(f"{ind}{v}bg = scalar.mulf {v}beta, {v}gg : f32")
        e(f"{ind}{v}gcd = scalar.subf {v}gtot, {v}g2 : f32")
        e(f"{ind}{v}gc = scalar.exp2f<afn> {v}gcd : f32")
        for nm, val in (("G2", "g2"), ("BETA", "beta"), ("GG", "gg"), ("BG", "bg"), ("GC", "gc")):
            e(f"{ind}{v}gr{nm} = index.add {gb}, %ga{nm} : index")
            e(f"{ind}view.store {v}{val}, %ga[{v}gr{nm}, %lane] : f32, view<18x32xf32>")
        e(f"{ind}kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)")
        return f"{v}t0"

    def emit_kkt_streaming(v: str, ind: str, t0: str) -> None:
        """Stream ks = 0..7 in a loop so ONLY 2 K fragments (16 VGPRs) are live instead of 16 (128 VGPRs)!"""
        e(f"{ind}{v}kr0a = index.add {t0}, %sub : index")
        e(f"{ind}{v}kr0 = index.assume {v}kr0a [lt({v}kr0a, %live)] : index")
        e(f"{ind}{v}kr1a = index.add {v}kr0a, %c16 : index")
        e(f"{ind}{v}kr1 = index.assume {v}kr1a [lt({v}kr1a, %live)] : index")
        e(f"{ind}{v}a00, {v}a10, {v}a11 = scf.for {v}ks = [%c0 to %c8 step %c1]({v}c00 = %zs : {V8}, {v}c10 = %zs : {V8}, {v}c11 = %zs : {V8}) -> ({V8}, {V8}, {V8}) {{")
        e(f"{ind}  {v}kk0 = index.mul {v}ks, %c16 : index")
        e(f"{ind}  {v}kk = index.add %k_rel, {v}kk0 : index")
        e(f"{ind}  {v}kv0 = vector.load %qkv_view[{v}kr0, {v}kk] : view<[%live]x10240xf16> -> {V16H}")
        e(f"{ind}  {v}kv1 = vector.load %qkv_view[{v}kr1, {v}kk] : view<[%live]x10240xf16> -> {V16H}")
        e(f"{ind}  {v}ka0 = vector.fragment<lhs> {v}kv0 shape [%m, %k] : {V16H}")
        e(f"{ind}  {v}kb0 = vector.fragment<rhs> {v}kv0 shape [%k, %n] : {V16H}")
        e(f"{ind}  {v}ka1 = vector.fragment<lhs> {v}kv1 shape [%m, %k] : {V16H}")
        e(f"{ind}  {v}kb1 = vector.fragment<rhs> {v}kv1 shape [%k, %n] : {V16H}")
        e(f"{ind}  {v}n00 = vector.mma {v}ka0, {v}kb0, {v}c00 : {V16H}, {V16H}, {V8}")
        e(f"{ind}  {v}n10 = vector.mma {v}ka1, {v}kb0, {v}c10 : {V16H}, {V16H}, {V8}")
        e(f"{ind}  {v}n11 = vector.mma {v}ka1, {v}kb1, {v}c11 : {V16H}, {V16H}, {V8}")
        e(f"{ind}  scf.yield {v}n00, {v}n10, {v}n11 : {V8}, {V8}, {V8}")
        e(f"{ind}}}")
        for (mi, nj), acc in (((0, 0), f"{v}a00"), ((1, 0), f"{v}a10"), ((1, 1), f"{v}a11")):
            p = f"{v}t{mi}{nj}"
            e(f"{ind}{p}mr = index.add %half, %c{16 * mi} : index")
            e(f"{ind}{p}n = index.add %sub, %c{16 * nj} : index")
            e(f"{ind}{p}gn = view.load %ga[{v}grG2, {p}n] : view<18x32xf32> -> f32")
            gms, bms, ms = [], [], []
            for i in range(8):
                e(f"{ind}{p}e{i}c = index.constant {2 * i} : index")
                e(f"{ind}{p}e{i} = index.add {p}mr, {p}e{i}c : index")
                e(f"{ind}{p}gm{i} = view.load %ga[{v}grG2, {p}e{i}] : view<18x32xf32> -> f32")
                e(f"{ind}{p}bm{i} = view.load %ga[{v}grBETA, {p}e{i}] : view<18x32xf32> -> f32")
                gms.append(f"{p}gm{i}")
                bms.append(f"{p}bm{i}")
                ms.append(f"{p}e{i}")
            e(f"{ind}{p}gm8 = vector.from_elements {', '.join(gms)} : {V8}")
            e(f"{ind}{p}bm8 = vector.from_elements {', '.join(bms)} : {V8}")
            e(f"{ind}{p}gn8 = vector.splat {p}gn : {V8}")
            e(f"{ind}{p}gd8 = vector.subf {p}gm8, {p}gn8 : {V8}")
            e(f"{ind}{p}gd8c = vector.minnumf {p}gd8, %zeros8 : {V8}")
            e(f"{ind}{p}ed8 = vector.exp2f<afn> {p}gd8c : {V8}")
            e(f"{ind}{p}sd8 = vector.mulf {acc}, {p}ed8 : {V8}")
            e(f"{ind}{p}ad8 = vector.mulf {p}sd8, {p}bm8 : {V8}")
            e(f"{ind}{p}adn8 = vector.negf {p}ad8 : {V8}")
            for i in range(8):
                e(f"{ind}{p}gt{i} = index.cmp ugt, {ms[i]}, {p}n : index")
                e(f"{ind}{p}ae{i} = vector.extract {p}adn8[{i}] : {V8} -> f32")
                e(f"{ind}{p}av{i} = scf.select {p}gt{i}, {p}ae{i}, %zero : f32")
                e(f"{ind}view.store {p}av{i}, %a_v[{p}n, {ms[i]}] : f32, view<32x36xf32>")
        e(f"{ind}kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)")

    def emit_solve(v: str, ind: str, tb: str, gb: str) -> None:
        accs = []
        for i in range(C):
            e(f"{ind}{v}ti{i}c = index.constant {i} : index")
            e(f"{ind}{v}tie{i} = index.cmp eq, {v}ti{i}c, %lane : index")
            e(f"{ind}{v}td{i} = scf.select {v}tie{i}, %one, %zero : f32")
            accs.append(f"{v}td{i}")
        t = []

        def col_loads(j: int) -> None:
            for q in range((j + 1) // 4, 8):
                e(f"{ind}{v}tc{j}_{q}c = index.constant {4 * q} : index")
                e(f"{ind}{v}tc{j}_{q} = vector.load %a_v[{v}ti{j}c, {v}tc{j}_{q}c] : view<32x36xf32> -> {V4}")

        for j in range(min(TPRE, C - 1)):
            col_loads(j)
        for j in range(C):
            t.append(accs[j])
            if j == C - 1:
                continue
            if TPRE:
                if j + TPRE < C - 1:
                    col_loads(j + TPRE)
                e(f"{ind}scf.schedule.fence")
            else:
                col_loads(j)
            for i in range(j + 1, C):
                q = i // 4
                e(f"{ind}{v}tx{j}_{i} = vector.extract {v}tc{j}_{q}[{i % 4}] : {V4} -> f32")
                e(f"{ind}{v}tf{j}_{i} = scalar.fmaf {v}tx{j}_{i}, {t[j]}, {accs[i]} : f32")
                accs[i] = f"{v}tf{j}_{i}"
        e(f"{ind}{v}grbe = index.add {gb}, %gaBETA : index")
        e(f"{ind}{v}tbe = view.load %ga[{v}grbe, %lane] : view<18x32xf32> -> f32")
        for i in range(C):
            e(f"{ind}{v}tw2_{i} = scalar.mulf {t[i]}, {v}tbe : f32")
            e(f"{ind}{v}th2_{i} = scalar.fptrunc {v}tw2_{i} : f32 to f16")
            e(f"{ind}{v}tr{i} = index.add {tb}, {v}ti{i}c : index")
            e(f"{ind}view.store {v}th2_{i}, %t2_v[{v}tr{i}, %lane] : f16, view<64x40xf16>")

    def emit_ostage(ind: str, acc: str, t: int, p: str) -> None:
        if not out_f16:
            e(f"{ind}%{p}tb0 = index.add %t0, %half : index")
            e(f"{ind}%{p}tb = index.add %{p}tb0, %c{16 * t} : index")
            for i in range(8):
                e(f"{ind}%{p}e{i} = vector.extract {acc}[{i}] : {V8} -> f32")
                e(f"{ind}%{p}t{i}c = index.constant {2 * i} : index")
                e(f"{ind}%{p}t{i}0 = index.add %{p}tb, %{p}t{i}c : index")
                e(f"{ind}%{p}t{i} = index.assume %{p}t{i}0 [lt(%{p}t{i}0, %live)] : index")
                e(f"{ind}view.store %{p}e{i}, %out_view[%{p}t{i}, %orow] : f32, view<[%live]x6144xf32>")
            return
        e(f"{ind}%{p}w = index.add %os_w, %c{16 * t} : index")
        for i in range(8):
            e(f"{ind}%{p}e{i} = vector.extract {acc}[{i}] : {V8} -> f32")
            e(f"{ind}%{p}s{i} = scalar.mulf<nnan|ninf|nsz> %{p}e{i}, %dno16_scale : f32")
            e(f"{ind}%{p}l{i} = scalar.minnumf<nnan> %{p}s{i}, %o16_hi : f32")
            e(f"{ind}%{p}c{i} = scalar.maxnumf<nnan> %{p}l{i}, %o16_lo : f32")
            e(f"{ind}%{p}h{i} = scalar.fptrunc %{p}c{i} : f32 to f16")
            e(f"{ind}%{p}r{i}c = index.constant {2 * i} : index")
            e(f"{ind}%{p}r{i}0 = index.add %{p}w, %half : index")
            e(f"{ind}%{p}r{i} = index.add %{p}r{i}0, %{p}r{i}c : index")
            e(f"{ind}view.store %{p}h{i}, %os_v[%{p}r{i}, %sub] : f16, view<256x16xf16>")

    def emit_oflush(ind: str, t0: str, t: int, p: str) -> None:
        if not out_f16:
            return
        e(f"{ind}%{p}w = index.add %os_w, %c{16 * t} : index")
        e(f"{ind}%{p}q = index.add %{p}w, %os_lr : index")
        e(f"{ind}%{p}v = vector.load %os_v[%{p}q, %os_lc] : view<256x16xf16> -> {V8H}")
        e(f"{ind}%{p}gt0 = index.add {t0}, %os_lr : index")
        e(f"{ind}%{p}gt1 = index.add %{p}gt0, %c{16 * t} : index")
        e(f"{ind}%{p}gt = index.assume %{p}gt1 [lt(%{p}gt1, %live)] : index")
        e(f"{ind}vector.store %{p}v, %out_view[%{p}gt, %os_gc] : {V8H}, view<[%live]x6144xf16>")

    # ---- Prologue: solver computes chunk 0 (GA[0], T2[0]) + chunk 1 (GA[1], -A^T) ----
    e(f"{B}scf.if %issv {{")
    t0_p0 = emit_gates("%sv_p0_", B + "  ", "%c0", "%c0")
    emit_kkt_streaming("%sv_p0_", B + "  ", t0_p0)
    emit_solve("%sv_p0_", B + "  ", "%c0", "%c0")
    e(f"{B}  %sv_c1 = index.min %c1, %lastc : index")
    t0_p1 = emit_gates("%sv_p1_", B + "  ", "%sv_c1", "%c6")
    emit_kkt_streaming("%sv_p1_", B + "  ", t0_p1)
    e(f"{B}}}")
    e(f"{B}kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")

    # ---- Main chunk loop: carries ONLY S^T (8 x V8 = 64 VGPRs)! Zero prefetch carry! ----
    carried = ", ".join(f"%s{j} = %si{j} : {V8}" for j in range(8))
    loop_res = ", ".join(f"%sf{j}" for j in range(8))
    e(f"{B}{loop_res} = scf.for %ci = [%c0 to %nchunks step %c1]({carried}) -> ({st_types}) {{")
    I = "        "
    J = I + "  "
    e(f"{I}%t0 = index.mul %ci, %c32 : index")
    e(f"{I}%par = index.rem %ci, %c2 : index")
    e(f"{I}%gpar = index.rem %ci, %c3 : index")
    e(f"{I}%gb = index.mul %gpar, %c6 : index")
    e(f"{I}%tb = index.mul %par, %c32 : index")

    # ---- Phase 1 (before barrier 1): row waves load & stage K, Q, Kt, V and flush prev O ----
    e(f"{I}scf.if %issv {{")
    e(f"{I}}} else {{")
    e(f"{J}%p1_tok0 = index.add %t0, %lt : index")
    e(f"{J}%p1_tok = index.assume %p1_tok0 [lt(%p1_tok0, %live)] : index")
    for nm, rel in (("k", "%k_rel"), ("q", "%q_rel"), ("v", "%v_rel")):
        e(f"{J}%p1_{nm}b = index.add {rel}, %dseg : index")
        for g in range(2):
            e(f"{J}%p1_{nm}a{g} = index.add %p1_{nm}b, %c{8 * g} : index")
            e(f"{J}%p1_{nm}v{g} = vector.load %qkv_view[%p1_tok, %p1_{nm}a{g}] : view<[%live]x10240xf16> -> {V8H}")
    if out_f16:
        e(f"{J}%has_po = index.cmp ugt, %ci, %c0 : index")
        e(f"{J}scf.if %has_po {{")
        e(f"{J}  %opc = index.sub %ci, %c1 : index")
        e(f"{J}  %opt0 = index.mul %opc, %c32 : index")
        for t in range(2):
            emit_oflush(J + "  ", "%opt0", t, f"ox{t}")
        e(f"{J}}}")
    for nm, row in (("k", "%lt"), ("q", "%qrow")):
        for p in range(2):
            e(f"{J}%{nm}d{p} = index.add %dseg, %c{8 * p} : index")
            e(f"{J}vector.store %p1_{nm}v{p}, %kq_l[{row}, %{nm}d{p}] : {V8H}, view<64x136xf16>")
        if nm == "k":
            for p in range(2):
                for i in range(8):
                    e(f"{J}%kt{p}{i}e = vector.extract %p1_kv{p}[{i}] : {V8H} -> f16")
                    e(f"{J}%kt{p}{i}c = index.constant {8 * p + i} : index")
                    e(f"{J}%kt{p}{i}r = index.add %kseg, %kt{p}{i}c : index")
                    e(f"{J}view.store %kt{p}{i}e, %kt_w[%kt{p}{i}r, %lt] : f16, view<136x40xf16>")
    for p in range(2):
        e(f"{J}%vd{p} = index.add %dseg, %c{8 * p} : index")
        e(f"{J}vector.store %p1_vv{p}, %vl_w[%lt, %vd{p}] : {V8H}, view<32x136xf16>")
    e(f"{I}}}")
    e(f"{I}kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")

    # ---- Phase 2 (between barrier 1 and barrier 2):
    #   solver wave: full 32-step solve of chunk ci + 1 -> T2[(ci + 1) % 2]
    #   row waves: waves 5..7 compute P = QK^T; all row waves compute KS = K S^T and O1 = Q S^T
    ko_types = ", ".join([V8] * 4)
    e(f"{I}%ka0, %ka1, %oa0, %oa1 = scf.if %issv -> ({ko_types}) {{")
    e(f"{J}%sv_cu1 = index.add %ci, %c1 : index")
    e(f"{J}%sv_par1 = index.rem %sv_cu1, %c2 : index")
    e(f"{J}%sv_tb1 = index.mul %sv_par1, %c32 : index")
    e(f"{J}%sv_g1 = index.rem %sv_cu1, %c3 : index")
    e(f"{J}%sv_gb1 = index.mul %sv_g1, %c6 : index")
    emit_solve("%sv_s_", J, "%sv_tb1", "%sv_gb1")
    e(f"{J}scf.yield %zeros8, %zeros8, %zeros8, %zeros8 : {ko_types}")
    e(f"{I}}} else {{")
    e(f"{J}%grG2 = index.add %gb, %gaG2 : index")
    e(f"{J}%hasp = index.cmp uge, %sgc, %c5 : index")
    e(f"{J}scf.if %hasp {{")
    K = J + "  "
    e(f"{K}%p2t = index.sub %sgc, %c5 : index")
    e(f"{K}%p2mi = index.min %p2t, %c1 : index")
    e(f"{K}%p2nj = index.div %p2t, %c2 : index")
    e(f"{K}%p2m0 = index.mul %p2mi, %c16 : index")
    e(f"{K}%p2n0 = index.mul %p2nj, %c16 : index")
    e(f"{K}%p2r = index.add %p2m0, %c32 : index")
    e(f"{K}%p2_acc = scf.for %p2c = [%c0 to %c8 step %c1](%p2a = %zs : {V8}) -> ({V8}) {{")
    e(f"{K}  %p2k = index.mul %p2c, %c16 : index")
    e(f"{K}  %p2la = vector.fragment.load<lhs> %kq_l[%p2r, %p2k] shape [%m, %k] : view<64x136xf16> -> {V16H}")
    e(f"{K}  %p2lb = vector.fragment.load<rhs> %kr_r[%p2k, %p2n0] shape [%k, %n] : view<128x32xf16, %kr_lay> -> {V16H}")
    e(f"{K}  %p2nx = vector.mma %p2la, %p2lb, %p2a : {V16H}, {V16H}, {V8}")
    e(f"{K}  scf.yield %p2nx : {V8}")
    e(f"{K}}}")
    e(f"{K}%p2mr = index.add %p2m0, %half : index")
    e(f"{K}%p2n = index.add %p2n0, %sub : index")
    e(f"{K}%gn = view.load %ga[%grG2, %p2n] : view<18x32xf32> -> f32")
    gms = []
    for i in range(8):
        e(f"{K}%p2e{i}c = index.constant {2 * i} : index")
        e(f"{K}%p2e{i} = index.add %p2mr, %p2e{i}c : index")
        e(f"{K}%gmx{i} = view.load %ga[%grG2, %p2e{i}] : view<18x32xf32> -> f32")
        gms.append(f"%gmx{i}")
    e(f"{K}%gm8 = vector.from_elements {', '.join(gms)} : {V8}")
    e(f"{K}%gn8 = vector.splat %gn : {V8}")
    e(f"{K}%gd8 = vector.subf %gm8, %gn8 : {V8}")
    e(f"{K}%gd8c = vector.minnumf %gd8, %zeros8 : {V8}")
    e(f"{K}%ed8 = vector.exp2f<afn> %gd8c : {V8}")
    e(f"{K}%sd8 = vector.mulf %p2_acc, %ed8 : {V8}")
    for i in range(8):
        e(f"{K}%pge{i} = index.cmp uge, %p2e{i}, %p2n : index")
        e(f"{K}%pe{i} = vector.extract %sd8[{i}] : {V8} -> f32")
        e(f"{K}%pv{i} = scf.select %pge{i}, %pe{i}, %zero : f32")
        e(f"{K}%ph{i} = scalar.fptrunc %pv{i} : f32 to f16")
        e(f"{K}view.store %ph{i}, %p_v[%p2e{i}, %p2n] : f16, view<32x40xf16>")
    e(f"{J}}}")
    for j in range(8):
        e(f"{J}%xk{j} = index.constant {16 * j} : index")
    ka, oa = ["%zs", "%zs"], ["%zs", "%zs"]
    for j in range(8):
        b = repack(J, f"%s{j}", f"sb{j}")
        for tt in range(2):
            e(f"{J}%xt{tt}_{j} = index.constant {16 * tt} : index")
            e(f"{J}%xa{tt}_{j} = vector.fragment.load<lhs> %kq_l[%xt{tt}_{j}, %xk{j}] shape [%m, %k] : view<64x136xf16> -> {V16H}")
            e(f"{J}%xc{tt}_{j} = vector.mma %xa{tt}_{j}, {b}, {ka[tt]} : {V16H}, {V16H}, {V8}")
            ka[tt] = f"%xc{tt}_{j}"
            e(f"{J}%oq{tt}_{j} = index.constant {32 + 16 * tt} : index")
            e(f"{J}%oa{tt}_{j} = vector.fragment.load<lhs> %kq_l[%oq{tt}_{j}, %xk{j}] shape [%m, %k] : view<64x136xf16> -> {V16H}")
            e(f"{J}%oc{tt}_{j} = vector.mma %oa{tt}_{j}, {b}, {oa[tt]} : {V16H}, {V16H}, {V8}")
            oa[tt] = f"%oc{tt}_{j}"
        e(f"{J}scf.schedule.fence")
    e(f"{J}scf.yield {ka[0]}, {ka[1]}, {oa[0]}, {oa[1]} : {ko_types}")
    e(f"{I}}}")
    e(f"{I}kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")

    # ---- Phase 5 (between barrier 2 and barrier 3):
    #   solver wave: gates + streaming KK^T of chunk ci + 2 -> GA[(ci + 2) % 3], a_v
    #   row waves: Vn = T2(V - 2^G KS), O = 2^G O1 + P Vn (O dies!), then S^T <- 2^G_C S^T + K^T Vn'
    new_s_res = ", ".join(f"%sn{j}" for j in range(8))
    e(f"{I}{new_s_res} = scf.if %issv -> ({st_types}) {{")
    e(f"{J}%sv_cu2 = index.add %ci, %c2 : index")
    e(f"{J}%sv_cn2 = index.min %sv_cu2, %lastc : index")
    e(f"{J}%sv_g2 = index.rem %sv_cu2, %c3 : index")
    e(f"{J}%sv_gb2 = index.mul %sv_g2, %c6 : index")
    t0_nx = emit_gates("%sv_n_", J, "%sv_cn2", "%sv_gb2")
    emit_kkt_streaming("%sv_n_", J, t0_nx)
    e(f"{J}scf.yield {', '.join(['%zeros8'] * 8)} : {st_types}")
    e(f"{I}}} else {{")
    e(f"{J}%grGG = index.add %gb, %gaGG : index")
    e(f"{J}%grGC = index.add %gb, %gaGC : index")
    for c in range(2):
        e(f"{J}%uk{c} = index.constant {16 * c} : index")
    # Compute Y = V - 2^G KS -> repack<rhs> by[0..1] (ka0/ka1 die immediately!)
    gt8 = []
    by = []
    for tt in range(2):
        e(f"{J}%ut{tt} = index.constant {16 * tt} : index")
        e(f"{J}%utb{tt} = index.add %tb, %ut{tt} : index")
        gts, vs = [], []
        for i in range(8):
            e(f"{J}%ux{tt}{i}c = index.constant {16 * tt + 2 * i} : index")
            e(f"{J}%ux{tt}{i} = index.add %half, %ux{tt}{i}c : index")
            e(f"{J}%gtx{tt}{i} = view.load %ga[%grGG, %ux{tt}{i}] : view<18x32xf32> -> f32")
            e(f"{J}%vxh{tt}{i} = view.load %vl_w[%ux{tt}{i}, %row] : view<32x136xf16> -> f16")
            e(f"{J}%vxf{tt}{i} = scalar.extf %vxh{tt}{i} : f16 to f32")
            gts.append(f"%gtx{tt}{i}")
            vs.append(f"%vxf{tt}{i}")
        e(f"{J}%gt8_{tt} = vector.from_elements {', '.join(gts)} : {V8}")
        e(f"{J}%vv8_{tt} = vector.from_elements {', '.join(vs)} : {V8}")
        e(f"{J}%ngt{tt} = vector.negf %gt8_{tt} : {V8}")
        e(f"{J}%yv{tt} = vector.fmaf %ngt{tt}, %ka{tt}, %vv8_{tt} : {V8}")
        gt8.append(f"%gt8_{tt}")
        by.append(repack(J, f"%yv{tt}", f"by{tt}"))
    e(f"{J}scf.schedule.fence")
    # Compute Vn = T2 * Y (keep raw f32 %vn0, %vn1 = 16 VGPRs), repack bvn, finish O FIRST (so oa, gt8, bvn all die!)
    vn_raw, bvn = [], []
    for tt in range(2):
        acc = "%zs"
        for c in range(2):
            e(f"{J}%ua{tt}{c} = vector.fragment.load<lhs> %t2_v[%utb{tt}, %uk{c}] shape [%m, %k] : view<64x40xf16> -> {V16H}")
            e(f"{J}%uc{tt}{c} = vector.mma %ua{tt}{c}, {by[c]}, {acc} : {V16H}, {V16H}, {V8}")
            acc = f"%uc{tt}{c}"
        vn_raw.append(acc)
        bvn.append(repack(J, acc, f"bvn{tt}"))
    for tt in range(2):
        e(f"{J}%o18_{tt} = vector.mulf %oa{tt}, {gt8[tt]} : {V8}")
        e(f"{J}%o1f{tt} = vector.fragment<init> %o18_{tt} shape [%m, %n] : {V8}")
        acc = f"%o1f{tt}"
        for c in range(tt + 1):
            e(f"{J}%pa{tt}{c} = vector.fragment.load<lhs> %p_v[%ut{tt}, %uk{c}] shape [%m, %k] : view<32x40xf16> -> {V16H}")
            e(f"{J}%pc{tt}{c} = vector.mma %pa{tt}{c}, {bvn[c]}, {acc} : {V16H}, {V16H}, {V8}")
            acc = f"%pc{tt}{c}"
        emit_ostage(J, acc, tt, f"os{tt}")
    e(f"{J}scf.schedule.fence")
    # Now oa, gt8, by, bvn are ALL dead! Compute Vn' = 2^(G_C - G) * Vn -> repack bvp -> update S^T!
    bvp = []
    for tt in range(2):
        gcs = []
        for i in range(8):
            e(f"{J}%gcx{tt}{i} = view.load %ga[%grGC, %ux{tt}{i}] : view<18x32xf32> -> f32")
            gcs.append(f"%gcx{tt}{i}")
        e(f"{J}%gc8_{tt} = vector.from_elements {', '.join(gcs)} : {V8}")
        e(f"{J}%vnp{tt} = vector.mulf {vn_raw[tt]}, %gc8_{tt} : {V8}")
        bvp.append(repack(J, f"%vnp{tt}", f"bvp{tt}"))
    e(f"{J}%gtot_r = view.load %ga[%grGC, %c0] : view<18x32xf32> -> f32")
    e(f"{J}%gg0_r = view.load %ga[%grGG, %c0] : view<18x32xf32> -> f32")
    e(f"{J}%gall = scalar.mulf %gtot_r, %gg0_r : f32")
    e(f"{J}%gall8 = vector.splat %gall : {V8}")
    new_s = []
    for j in range(8):
        e(f"{J}%ktr{j} = index.constant {17 * j} : index")
        e(f"{J}%sd{j} = vector.mulf %s{j}, %gall8 : {V8}")
        e(f"{J}%sdf{j} = vector.fragment<init> %sd{j} shape [%m, %n] : {V8}")
        acc = f"%sdf{j}"
        for c in range(2):
            e(f"{J}%ka_u{j}{c} = vector.fragment.load<lhs> %kt_w[%ktr{j}, %uk{c}] shape [%m, %k] : view<136x40xf16> -> {V16H}")
            e(f"{J}%kc_u{j}{c} = vector.mma %ka_u{j}{c}, {bvp[c]}, {acc} : {V16H}, {V16H}, {V8}")
            acc = f"%kc_u{j}{c}"
        new_s.append(acc)
        e(f"{J}scf.schedule.fence")
    e(f"{J}scf.yield {', '.join(new_s)} : {st_types}")
    e(f"{I}}}")
    e(f"{I}kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    e(f"{I}scf.yield {', '.join(f'%sn{j}' for j in range(8))} : {st_types}")
    e(f"{B}}}")

    # ---- Epilogue: row waves flush final chunk's O (if f16) and store final state S^T -> S ----
    e(f"{B}scf.if %issv {{")
    e(f"{B}}} else {{")
    if out_f16:
        e(f"{B}  %oplast = index.mul %lastc, %c32 : index")
        for tt in range(2):
            emit_oflush(B + "  ", "%oplast", tt, f"ol{tt}")
    for j in range(8):
        e(f"{B}  %fq{j}c = index.constant {16 * j} : index")
        e(f"{B}  %fq{j}a = index.add %fq{j}c, %sb8h : index")
        e(f"{B}  %fq{j}b = index.add %fq{j}a, %c4 : index")
        fe = []
        for i in range(8):
            e(f"{B}  %fe{j}_{i} = vector.extract %sf{j}[{i}] : {V8} -> f32")
            fe.append(f"%fe{j}_{i}")
        send = []
        for k in range(4):
            e(f"{B}  %fs{j}_{k} = scf.select %shi, {fe[k]}, {fe[4 + k]} : f32")
            send.append(f"%fs{j}_{k}")
        pk = swap_halves(B + "  ", f"so{j}", send)
        ov = []
        for k in range(4):
            e(f"{B}  %fo{j}_{2 * k} = scf.select %shi, {pk[k]}, {fe[k]} : f32")
            e(f"{B}  %fo{j}_{2 * k + 1} = scf.select %shi, {fe[4 + k]}, {pk[k]} : f32")
            ov += [f"%fo{j}_{2 * k}", f"%fo{j}_{2 * k + 1}"]
        for hi, hlf in enumerate(("a", "b")):
            e(f"{B}  %fv{j}{hlf} = vector.from_elements {', '.join(ov[4 * hi:4 * hi + 4])} : {V4}")
            e(f"{B}  vector.store %fv{j}{hlf}, %state_out_view[%h, %row, %fq{j}{hlf}] : {V4}, view<48x128x128xf32>")
    e(f"{B}}}")
    e(f"{S}}}")

    e(f"{S}%head_sum = index.add %within_span, %stride_heads : index")
    e(f"{S}%carry = index.div %head_sum, %c48 : index")
    e(f"{S}%next_head = index.rem %head_sum, %c48 : index")
    e(f"{S}%advance = index.add %stride_spans, %carry : index")
    e(f"{S}%remaining = index.sub %span_count, %span : index")
    e(f"{S}%bounded_advance = index.min %advance, %remaining : index")
    e(f"{S}%next_span = index.add %span, %bounded_advance : index")
    e(f"{S}scf.yield %next_span, %next_head : index, index")
    e("  }")
    e("  kernel.return")
    e("}")


def gen() -> str:
    L: list[str] = []
    e = L.append
    e("// GENERATED by model/gen_gdn_chunk.py -- edit the generator.")
    e("// State-stationary chunked (WY-form, C=32, F16 WMMA) Gated DeltaNet span kernels.")
    e("// Processes floor(live / 32) full chunks per span (1 WG/head, 9 waves); tail tokens")
    e("// (< 32) are completed by @qwen38_gdn_recurrent_tail_spans / _tail_f16_spans.")
    e("")
    e("amdgpu.target<gfx11-generic> @qwen38_gdn_chunk_w32 {subgroup_size = 32}")
    e("")
    e("func.decl @qwen38_gdn_key_head_for_value_head(%head: index) -> (index)")
    e("func.decl readonly @qwen38_span_count(%epoch: buffer) -> (index)")
    e("func.decl @qwen38_span_binding(%epoch: buffer, %span: index) -> (offset, index, index)")
    e("func.decl @qwen38_row_gdn_binding(%epoch: buffer, %control_origin: offset, %rows: buffer, %row: index, %layer_origin: offset) -> (offset, offset, i1)")
    e("")
    e("func.def pure inline @qwen38_gdn_chunk_workgroups(%capacity: index) -> (index) {")
    e("  %spans = index.assume %capacity [range(%capacity, 0, 2147483647)] : index")
    e("  %work_per_span = index.constant 48 : index")
    e("  %budget = index.constant 160 : index")
    e("  %max_spans = index.constant 4 : index")
    e("  %active_spans = index.min %spans, %max_spans : index")
    e("  %work = index.mul %active_spans, %work_per_span : index")
    e("  %groups = index.min %work, %budget : index")
    e("  func.return %groups : index")
    e("}")
    e("")
    emit_kernel(L, "qwen38_gdn_chunk_spans", out_f16=False)
    e("")
    emit_kernel(L, "qwen38_gdn_chunk_f16_spans", out_f16=True)
    return "\n".join(L) + "\n"


def main() -> int:
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "model/program/wide1024/kernel/gdn_chunk.loom")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(gen())
    print(f"Wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
