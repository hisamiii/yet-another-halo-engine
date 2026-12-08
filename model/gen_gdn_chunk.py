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

# LDS pool layout (bytes): total = 42,880 B <= 43,690 B -> 3 WGs/WGP (60 >= 48 heads in 1 wave!)
# OS (8,192 B) is overlaid on the dead Q half of KQ (KQ + 8,704..17,408) in Phase 5 after Barrier 2.
KQ = 0
OS = KQ + 32 * 136 * 2      # 8704  (overlays Q in Phase 5; 8192 B <= 8704 B)
KT = KQ + 64 * 136 * 2      # 17408
AF = KT + 136 * 40 * 2      # 28288
PP = AF + 32 * 36 * 4       # 32896
T2 = PP + 32 * 40 * 2       # 35456
GA = T2 + 64 * 40 * 2       # 40576
POOL = GA + 18 * 32 * 4     # 42880
assert POOL <= 43690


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
    for v in (0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 31, 32, 36, 40, 48, 64, 128, 136, 255, 2048, 4096):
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
    o = region("af", AF)
    e(f"  %a_v = buffer.view %pool[{o}] : buffer -> view<32x36xf32>")
    e(f"  %a_f = buffer.view %pool[{o}] : buffer -> view<1152xf32>")
    o = region("pp", PP)
    e(f"  %p_v = buffer.view %pool[{o}] : buffer -> view<32x40xf16>")
    e(f"  %p_f = buffer.view %pool[{o}] : buffer -> view<1280xf16>")
    o = region("t2", T2)
    e(f"  %t2_v = buffer.view %pool[{o}] : buffer -> view<64x40xf16>")
    o = region("ga", GA)
    e(f"  %ga = buffer.view %pool[{o}] : buffer -> view<18x32xf32>")
    e(f"  %ga_f = buffer.view %pool[{o}] : buffer -> view<576xf32>")
    o = region("os", OS)
    e(f"  %os_v = buffer.view %pool[{o}] : buffer -> view<256x16xf16>")
    e(f"  %os_f = buffer.view %pool[{o}] : buffer -> view<4096xf16>")
    for i, nm in enumerate(("LG", "G2", "BETA", "BG", "GC", "GG")):
        e(f"  %ga{nm} = index.constant {i} : index")

    e("  %tid0 = kernel.workitem.id<x> : index")
    e("  %tid = index.assume %tid0 [range(%tid0, 0, 287)] : index")
    e("  %sg0 = kernel.subgroup.id : index")
    e("  %sg = index.assume %sg0 [range(%sg0, 0, 8)] : index")
    e("  %lane = index.rem %tid, %c32 : index")
    e("  %sub = index.rem %lane, %c16 : index")
    e("  %half = index.div %lane, %c16 : index")
    e("  %lane_i32 = index.cast %lane : index to i32")
    e("  %lane_bits = scalar.bitcast %lane_i32 : i32 to f32")
    e("  %half_i32 = index.cast %half : index to i32")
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
    e(f"{B}%qkv_view = buffer.view %qkv_na[%qkv_origin] : buffer -> view<[%live]x10240xf16>")
    e(f"{B}%alpha_view = buffer.view %alpha_na[%gate_origin] : buffer -> view<[%live]x48xf32>")
    e(f"{B}%beta_view = buffer.view %beta_na[%gate_origin] : buffer -> view<[%live]x48xf32>")
    e(f"{B}%out_origin = index.scale %token_begin, %output_row_bytes : index, offset -> offset")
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
    e(f"{B}%vrow = index.add %v_rel, %row : index")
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
        # Store bitcast(i32 lane) in unused gaLG slot so loop-body i32 comparisons use inline 0..31 immediates & stay opaque to LICM!
        e(f"{ind}{v}grLG = index.add {gb}, %gaLG : index")
        e(f"{ind}view.store %lane_bits, %ga[{v}grLG, %lane] : f32, view<18x32xf32>")
        e(f"{ind}kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)")
        return f"{v}t0"

    def emit_kkt_streaming(v: str, ind: str, t0: str, gb: str) -> None:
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
            e(f"{ind}{p}nf_b = view.load %ga[{v}grLG, {p}n] : view<18x32xf32> -> f32")
            e(f"{ind}{p}ni = scalar.bitcast {p}nf_b : f32 to i32")
            e(f"{ind}{p}g2b = index.madd {v}grG2, %c32, {p}mr : index")
            e(f"{ind}{p}beb = index.madd {v}grBETA, %c32, {p}mr : index")
            gms, bms, ms = [], [], []
            for i in range(8):
                e(f"{ind}{p}e{i}c = index.constant {2 * i} : index")
                e(f"{ind}{p}g2i{i}0 = index.add {p}g2b, {p}e{i}c : index")
                e(f"{ind}{p}g2i{i} = index.assume {p}g2i{i}0 [range({p}g2i{i}0, 0, 575)] : index")
                e(f"{ind}{p}bei{i}0 = index.add {p}beb, {p}e{i}c : index")
                e(f"{ind}{p}bei{i} = index.assume {p}bei{i}0 [range({p}bei{i}0, 0, 575)] : index")
                e(f"{ind}{p}gm{i} = view.load %ga_f[{p}g2i{i}] : view<576xf32> -> f32")
                e(f"{ind}{p}bm{i} = view.load %ga_f[{p}bei{i}] : view<576xf32> -> f32")
                gms.append(f"{p}gm{i}")
                bms.append(f"{p}bm{i}")
                ms.append(f"{p}e{i}c")
            e(f"{ind}{p}gm8 = vector.from_elements {', '.join(gms)} : {V8}")
            e(f"{ind}{p}bm8 = vector.from_elements {', '.join(bms)} : {V8}")
            e(f"{ind}{p}gn8 = vector.splat {p}gn : {V8}")
            e(f"{ind}{p}gd8 = vector.subf {p}gm8, {p}gn8 : {V8}")
            e(f"{ind}{p}gd8c = vector.minnumf {p}gd8, %zeros8 : {V8}")
            e(f"{ind}{p}ed8 = vector.exp2f<afn> {p}gd8c : {V8}")
            e(f"{ind}{p}sd8 = vector.mulf {acc}, {p}ed8 : {V8}")
            e(f"{ind}{p}ad8 = vector.mulf {p}sd8, {p}bm8 : {V8}")
            e(f"{ind}{p}adn8 = vector.negf {p}ad8 : {V8}")
            e(f"{ind}{p}ni_mh = scalar.subi {p}ni, %half_i32 : i32")
            e(f"{ind}{p}af_b = index.madd {p}n, %c36, {p}mr : index")
            for i in range(8):
                e(f"{ind}{p}ei{i}c = scalar.constant {16 * mi + 2 * i} : i32")
                e(f"{ind}{p}gt{i} = scalar.cmpi sgt, {p}ei{i}c, {p}ni_mh : i32")
                e(f"{ind}{p}ae{i} = vector.extract {p}adn8[{i}] : {V8} -> f32")
                e(f"{ind}{p}av{i} = scf.select {p}gt{i}, {p}ae{i}, %zero : f32")
                e(f"{ind}{p}afi{i}0 = index.add {p}af_b, {ms[i]} : index")
                e(f"{ind}{p}afi{i} = index.assume {p}afi{i}0 [range({p}afi{i}0, 0, 1151)] : index")
                e(f"{ind}view.store {p}av{i}, %a_f[{p}afi{i}] : f32, view<1152xf32>")
        e(f"{ind}kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)")

    def emit_solve(v: str, ind: str, tb: str, gb: str) -> None:
        # Load beta[lane] and opaque i32(lane) from gaLG so diagonal injection happens right at step j
        # using inline i32 immediates 0..31 (0 constant VGPRs, 0 hoisted SGPR masks -> 0 spills <=192 VGPR!).
        e(f"{ind}{v}grbe = index.add {gb}, %gaBETA : index")
        e(f"{ind}{v}tbe = view.load %ga[{v}grbe, %lane] : view<18x32xf32> -> f32")
        e(f"{ind}{v}grlg = index.add {gb}, %gaLG : index")
        e(f"{ind}{v}lnb = view.load %ga[{v}grlg, %lane] : view<18x32xf32> -> f32")
        e(f"{ind}{v}lni = scalar.bitcast {v}lnb : f32 to i32")
        for i in range(C):
            e(f"{ind}{v}ti{i}c = index.constant {i} : index")
        accs = ["%zero"] * C
        t = []

        # Stream V4 column chunks (only 4-8 VGPRs live instead of 64 VGPRs -> 0 spills at <=192 VGPR!)
        for j in range(C):
            e(f"{ind}{v}ji{j} = scalar.constant {j} : i32")
            e(f"{ind}{v}jeq{j} = scalar.cmpi eq, {v}lni, {v}ji{j} : i32")
            e(f"{ind}{v}tj{j} = scf.select {v}jeq{j}, {v}tbe, {accs[j]} : f32")
            t.append(f"{v}tj{j}")
            if j == C - 1:
                continue
            q0 = (j + 1) // 4
            e(f"{ind}{v}tc{j}_{q0}c = index.constant {4 * q0} : index")
            e(f"{ind}{v}tc{j}_{q0} = vector.load %a_v[{v}ti{j}c, {v}tc{j}_{q0}c] : view<32x36xf32> -> {V4}")
            for q in range(q0, 8):
                if q + 1 < 8:
                    e(f"{ind}{v}tc{j}_{q + 1}c = index.constant {4 * (q + 1)} : index")
                    e(f"{ind}{v}tc{j}_{q + 1} = vector.load %a_v[{v}ti{j}c, {v}tc{j}_{q + 1}c] : view<32x36xf32> -> {V4}")
                i_lo = max(j + 1, 4 * q)
                i_hi = min(C, 4 * (q + 1))
                for i in range(i_lo, i_hi):
                    e(f"{ind}{v}tx{j}_{i} = vector.extract {v}tc{j}_{q}[{i % 4}] : {V4} -> f32")
                    e(f"{ind}{v}tf{j}_{i} = scalar.fmaf {v}tx{j}_{i}, {t[j]}, {accs[i]} : f32")
                    accs[i] = f"{v}tf{j}_{i}"
                e(f"{ind}scf.schedule.fence")
        for i in range(C):
            e(f"{ind}{v}th2_{i} = scalar.fptrunc {t[i]} : f32 to f16")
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
        e(f"{ind}%{p}r0 = index.add %{p}w, %half : index")
        e(f"{ind}%{p}fb = index.madd %{p}r0, %c16, %sub : index")
        for i in range(8):
            e(f"{ind}%{p}e{i} = vector.extract {acc}[{i}] : {V8} -> f32")
            e(f"{ind}%{p}s{i} = scalar.mulf<nnan|ninf|nsz> %{p}e{i}, %dno16_scale : f32")
            e(f"{ind}%{p}l{i} = scalar.minnumf<nnan> %{p}s{i}, %o16_hi : f32")
            e(f"{ind}%{p}c{i} = scalar.maxnumf<nnan> %{p}l{i}, %o16_lo : f32")
            e(f"{ind}%{p}h{i} = scalar.fptrunc %{p}c{i} : f32 to f16")
            e(f"{ind}%{p}fc{i} = index.constant {32 * i} : index")
            e(f"{ind}%{p}fi{i}0 = index.add %{p}fb, %{p}fc{i} : index")
            e(f"{ind}%{p}fi{i} = index.assume %{p}fi{i}0 [range(%{p}fi{i}0, 0, 4095)] : index")
            e(f"{ind}view.store %{p}h{i}, %os_f[%{p}fi{i}] : f16, view<4096xf16>")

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
    emit_kkt_streaming("%sv_p0_", B + "  ", t0_p0, "%c0")
    emit_solve("%sv_p0_", B + "  ", "%c0", "%c0")
    e(f"{B}  %sv_c1 = index.min %c1, %lastc : index")
    t0_p1 = emit_gates("%sv_p1_", B + "  ", "%sv_c1", "%c6")
    emit_kkt_streaming("%sv_p1_", B + "  ", t0_p1, "%c6")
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

    # ---- Phase 1 (before barrier 1): row waves load & stage K, Q, Kt ----
    e(f"{I}scf.if %issv {{")
    e(f"{I}}} else {{")
    e(f"{J}%p1_tok0 = index.add %t0, %lt : index")
    e(f"{J}%p1_tok = index.assume %p1_tok0 [lt(%p1_tok0, %live)] : index")
    for nm, rel in (("k", "%k_rel"), ("q", "%q_rel")):
        e(f"{J}%p1_{nm}b = index.add {rel}, %dseg : index")
        for g in range(2):
            e(f"{J}%p1_{nm}a{g} = index.add %p1_{nm}b, %c{8 * g} : index")
            e(f"{J}%p1_{nm}v{g} = vector.load %qkv_view[%p1_tok, %p1_{nm}a{g}] : view<[%live]x10240xf16> -> {V8H}")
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
    e(f"{K}%p2g2b = index.madd %grG2, %c32, %p2mr : index")
    e(f"{K}%p2grlg = index.add %gb, %gaLG : index")
    e(f"{K}%p2lgb = index.madd %p2grlg, %c32, %p2mr : index")
    gms = []
    for i in range(8):
        e(f"{K}%p2e{i}c = index.constant {2 * i} : index")
        e(f"{K}%p2g2i{i}0 = index.add %p2g2b, %p2e{i}c : index")
        e(f"{K}%p2g2i{i} = index.assume %p2g2i{i}0 [range(%p2g2i{i}0, 0, 575)] : index")
        e(f"{K}%gmx{i} = view.load %ga_f[%p2g2i{i}] : view<576xf32> -> f32")
        gms.append(f"%gmx{i}")
    e(f"{K}%gm8 = vector.from_elements {', '.join(gms)} : {V8}")
    e(f"{K}%gn8 = vector.splat %gn : {V8}")
    e(f"{K}%gd8 = vector.subf %gm8, %gn8 : {V8}")
    e(f"{K}%gd8c = vector.minnumf %gd8, %zeros8 : {V8}")
    e(f"{K}%ed8 = vector.exp2f<afn> %gd8c : {V8}")
    e(f"{K}%sd8 = vector.mulf %p2_acc, %ed8 : {V8}")
    e(f"{K}%p2nb = view.load %ga[%p2grlg, %p2n] : view<18x32xf32> -> f32")
    e(f"{K}%p2ni = scalar.bitcast %p2nb : f32 to i32")
    e(f"{K}%p2fb = index.madd %p2mr, %c40, %p2n : index")
    for i in range(8):
        e(f"{K}%p2lgi{i}0 = index.add %p2lgb, %p2e{i}c : index")
        e(f"{K}%p2lgi{i} = index.assume %p2lgi{i}0 [range(%p2lgi{i}0, 0, 575)] : index")
        e(f"{K}%p2eb{i} = view.load %ga_f[%p2lgi{i}] : view<576xf32> -> f32")
        e(f"{K}%p2ei{i} = scalar.bitcast %p2eb{i} : f32 to i32")
        e(f"{K}%pge{i} = scalar.cmpi uge, %p2ei{i}, %p2ni : i32")
        e(f"{K}%pe{i} = vector.extract %sd8[{i}] : {V8} -> f32")
        e(f"{K}%pv{i} = scf.select %pge{i}, %pe{i}, %zero : f32")
        e(f"{K}%ph{i} = scalar.fptrunc %pv{i} : f32 to f16")
        e(f"{K}%p2fc{i} = index.constant {80 * i} : index")
        e(f"{K}%p2fi{i}0 = index.add %p2fb, %p2fc{i} : index")
        e(f"{K}%p2fi{i} = index.assume %p2fi{i}0 [range(%p2fi{i}0, 0, 1279)] : index")
        e(f"{K}view.store %ph{i}, %p_f[%p2fi{i}] : f16, view<1280xf16>")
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
    emit_kkt_streaming("%sv_n_", J, t0_nx, "%sv_gb2")
    e(f"{J}scf.yield {', '.join(['%zeros8'] * 8)} : {st_types}")
    e(f"{I}}} else {{")
    e(f"{J}%grGG = index.add %gb, %gaGG : index")
    e(f"{J}%grGC = index.add %gb, %gaGC : index")
    for c in range(2):
        e(f"{J}%uk{c} = index.constant {16 * c} : index")
    # Staged Phase 5 to keep peak VGPRs <= 168 (unlocks 3 WGs/WGP = all 48 heads in 1 dispatch wave!):
    # T2 is lower-triangular (T2[0,1] == 0), so tt=0 only needs by[0].
    # Stage A (tt=0): by0 -> vn0 -> bvn0 -> O[0]+ostage(0) + pc10 -> bvp0 -> S^T_mid = gall*S^T + KT[:,0]*bvp0.
    #   Now ka0, oa0, gt8_0, bvn0, vn0, bvp0 are ALL dead before tt=1!
    # Stage B (tt=1): by1 -> vn1 -> bvn1 -> O[1]+ostage(1) -> oflush(0,1) -> bvp1 -> S^T_new = S^T_mid + KT[:,1]*bvp1.
    e(f"{J}%ut0 = index.constant 0 : index")
    e(f"{J}%ut1 = index.constant 16 : index")
    e(f"{J}%utb0 = index.add %tb, %ut0 : index")
    e(f"{J}%utb1 = index.add %tb, %ut1 : index")
    e(f"{J}%grGG_h = index.madd %grGG, %c32, %half : index")
    e(f"{J}%grGC_h = index.madd %grGC, %c32, %half : index")
    e(f"{J}%t0_h = index.add %t0, %half : index")
    mid_s = []
    new_s = []
    for tt in range(2):
        gts, vs = [], []
        for i in range(8):
            e(f"{J}%ux{tt}{i}c = index.constant {16 * tt + 2 * i} : index")
            e(f"{J}%ggi{tt}{i}0 = index.add %grGG_h, %ux{tt}{i}c : index")
            e(f"{J}%ggi{tt}{i} = index.assume %ggi{tt}{i}0 [range(%ggi{tt}{i}0, 0, 575)] : index")
            e(f"{J}%gtx{tt}{i} = view.load %ga_f[%ggi{tt}{i}] : view<576xf32> -> f32")
            e(f"{J}%vtg0_{tt}{i} = index.add %t0_h, %ux{tt}{i}c : index")
            e(f"{J}%vtg_{tt}{i} = index.assume %vtg0_{tt}{i} [lt(%vtg0_{tt}{i}, %live)] : index")
            e(f"{J}%vxh{tt}{i} = view.load %qkv_view[%vtg_{tt}{i}, %vrow] : view<[%live]x10240xf16> -> f16")
            e(f"{J}%vxf{tt}{i} = scalar.extf %vxh{tt}{i} : f16 to f32")
            gts.append(f"%gtx{tt}{i}")
            vs.append(f"%vxf{tt}{i}")
        e(f"{J}%gt8_{tt} = vector.from_elements {', '.join(gts)} : {V8}")
        e(f"{J}%vv8_{tt} = vector.from_elements {', '.join(vs)} : {V8}")
        if tt == 0:
            e(f"{J}%o18_0 = vector.mulf %oa0, %gt8_0 : {V8}")
        e(f"{J}%ngt{tt} = vector.negf %gt8_{tt} : {V8}")
        e(f"{J}%yv{tt} = vector.fmaf %ngt{tt}, %ka{tt}, %vv8_{tt} : {V8}")
        by_cur = repack(J, f"%yv{tt}", f"by{tt}")
        if tt == 0:
            by0 = by_cur
            # vn0 = T2[0,0] * by0 (T2[0,1] == 0!)
            e(f"{J}%ua00 = vector.fragment.load<lhs> %t2_v[%utb0, %uk0] shape [%m, %k] : view<64x40xf16> -> {V16H}")
            e(f"{J}%uc00 = vector.mma %ua00, {by0}, %zs : {V16H}, {V16H}, {V8}")
            bvn0 = repack(J, "%uc00", "bvn0")
            e(f"{J}scf.schedule.fence")
            # O[0] = o18_0 + P[0,0] * bvn0 -> stage immediately (o18_0 dies!)
            e(f"{J}%o1f0 = vector.fragment<init> %o18_0 shape [%m, %n] : {V8}")
            e(f"{J}%pa00 = vector.fragment.load<lhs> %p_v[%ut0, %uk0] shape [%m, %k] : view<32x40xf16> -> {V16H}")
            e(f"{J}%pc00 = vector.mma %pa00, {bvn0}, %o1f0 : {V16H}, {V16H}, {V8}")
            emit_ostage(J, "%pc00", 0, "os0")
            e(f"{J}scf.schedule.fence")
            # Merge oa1 * gt8_1 directly into pc10 accumulator so oa1 (8 VGPRs!) dies BEFORE S^T c=0 update!
            gts1_pre = []
            for i in range(8):
                e(f"{J}%ux1p{i}c = index.constant {16 + 2 * i} : index")
                e(f"{J}%ggp1{i}0 = index.add %grGG_h, %ux1p{i}c : index")
                e(f"{J}%ggp1{i} = index.assume %ggp1{i}0 [range(%ggp1{i}0, 0, 575)] : index")
                e(f"{J}%gtp1{i} = view.load %ga_f[%ggp1{i}] : view<576xf32> -> f32")
                gts1_pre.append(f"%gtp1{i}")
            e(f"{J}%gt8_1p = vector.from_elements {', '.join(gts1_pre)} : {V8}")
            e(f"{J}%o18_1p = vector.mulf %oa1, %gt8_1p : {V8}")
            e(f"{J}%o1f1p = vector.fragment<init> %o18_1p shape [%m, %n] : {V8}")
            # P[1,0] * bvn0 + o18_1p -> bvn0 AND oa1 both die BEFORE bvp0 & S^T c=0!
            e(f"{J}%pa10 = vector.fragment.load<lhs> %p_v[%ut1, %uk0] shape [%m, %k] : view<32x40xf16> -> {V16H}")
            e(f"{J}%pc10 = vector.mma %pa10, {bvn0}, %o1f1p : {V16H}, {V16H}, {V8}")
            # Apply c=0 of S^T update NOW so uc00 and bvp0 die BEFORE tt=1!
            gcs0 = []
            for i in range(8):
                e(f"{J}%gci0{i}0 = index.add %grGC_h, %ux0{i}c : index")
                e(f"{J}%gci0{i} = index.assume %gci0{i}0 [range(%gci0{i}0, 0, 575)] : index")
                e(f"{J}%gcx0{i} = view.load %ga_f[%gci0{i}] : view<576xf32> -> f32")
                gcs0.append(f"%gcx0{i}")
            e(f"{J}%gc8_0 = vector.from_elements {', '.join(gcs0)} : {V8}")
            e(f"{J}%vnp0 = vector.mulf %uc00, %gc8_0 : {V8}")
            bvp0 = repack(J, "%vnp0", "bvp0")
            e(f"{J}scf.schedule.fence")
            e(f"{J}%gtot_r = view.load %ga[%grGC, %c0] : view<18x32xf32> -> f32")
            e(f"{J}%gg0_r = view.load %ga[%grGG, %c0] : view<18x32xf32> -> f32")
            e(f"{J}%gall = scalar.mulf %gtot_r, %gg0_r : f32")
            e(f"{J}%gall8 = vector.splat %gall : {V8}")
            for j in range(8):
                e(f"{J}%ktr{j} = index.constant {17 * j} : index")
                e(f"{J}%sd{j} = vector.mulf %s{j}, %gall8 : {V8}")
                e(f"{J}%sdf{j} = vector.fragment<init> %sd{j} shape [%m, %n] : {V8}")
                e(f"{J}%ka_u{j}0 = vector.fragment.load<lhs> %kt_w[%ktr{j}, %uk0] shape [%m, %k] : view<136x40xf16> -> {V16H}")
                e(f"{J}%kc_u{j}0 = vector.mma %ka_u{j}0, {bvp0}, %sdf{j} : {V16H}, {V16H}, {V8}")
                mid_s.append(f"%kc_u{j}0")
                e(f"{J}scf.schedule.fence")
        else:
            by1 = by_cur
            # vn1 = T2[1,0] * by0 + T2[1,1] * by1 (by0 and by1 die!)
            e(f"{J}%ua10 = vector.fragment.load<lhs> %t2_v[%utb1, %uk0] shape [%m, %k] : view<64x40xf16> -> {V16H}")
            e(f"{J}%uc10 = vector.mma %ua10, {by0}, %zs : {V16H}, {V16H}, {V8}")
            e(f"{J}%ua11 = vector.fragment.load<lhs> %t2_v[%utb1, %uk1] shape [%m, %k] : view<64x40xf16> -> {V16H}")
            e(f"{J}%uc11 = vector.mma %ua11, {by1}, %uc10 : {V16H}, {V16H}, {V8}")
            bvn1 = repack(J, "%uc11", "bvn1")
            e(f"{J}scf.schedule.fence")
            # O[1] = pc10 + P[1,1] * bvn1 (pc10 already includes o18_1!) -> stage & flush immediately!
            e(f"{J}%pa11 = vector.fragment.load<lhs> %p_v[%ut1, %uk1] shape [%m, %k] : view<32x40xf16> -> {V16H}")
            e(f"{J}%pc11 = vector.mma %pa11, {bvn1}, %pc10 : {V16H}, {V16H}, {V8}")
            emit_ostage(J, "%pc11", 1, "os1")
            if out_f16:
                e(f"{J}kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)")
                for ft in range(2):
                    emit_oflush(J, "%t0", ft, f"ox{ft}")
            e(f"{J}scf.schedule.fence")
            # Apply c=1 of S^T update!
            gcs1 = []
            for i in range(8):
                e(f"{J}%gci1{i}0 = index.add %grGC_h, %ux1{i}c : index")
                e(f"{J}%gci1{i} = index.assume %gci1{i}0 [range(%gci1{i}0, 0, 575)] : index")
                e(f"{J}%gcx1{i} = view.load %ga_f[%gci1{i}] : view<576xf32> -> f32")
                gcs1.append(f"%gcx1{i}")
            e(f"{J}%gc8_1 = vector.from_elements {', '.join(gcs1)} : {V8}")
            e(f"{J}%vnp1 = vector.mulf %uc11, %gc8_1 : {V8}")
            bvp1 = repack(J, "%vnp1", "bvp1")
            for j in range(8):
                e(f"{J}%ka_u{j}1 = vector.fragment.load<lhs> %kt_w[%ktr{j}, %uk1] shape [%m, %k] : view<136x40xf16> -> {V16H}")
                e(f"{J}%kc_u{j}1 = vector.mma %ka_u{j}1, {bvp1}, {mid_s[j]} : {V16H}, {V16H}, {V8}")
                new_s.append(f"%kc_u{j}1")
                e(f"{J}scf.schedule.fence")
    e(f"{J}scf.yield {', '.join(new_s)} : {st_types}")
    e(f"{I}}}")
    e(f"{I}kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    e(f"{I}scf.yield {', '.join(f'%sn{j}' for j in range(8))} : {st_types}")
    e(f"{B}}}")

    # ---- Epilogue: row waves store final state S^T -> S ----
    e(f"{B}scf.if %issv {{")
    e(f"{B}}} else {{")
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
