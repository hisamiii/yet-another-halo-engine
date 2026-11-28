#!/usr/bin/env python3
"""Stage 3 Exit Gate: GPU (rdna://0) <-> NPU (xdna://0?columns=8) ping-pong
and runtime-PM autosuspend recovery inside patched loom-serve 0.3.0.

Tests:
  1. 1,000 chained GPU -> NPU (8-column AIE2P) -> GPU shared-memory ping-pong
     iterations using zero-host-wait HAL timeline semaphores (runner.fence,
     runner.stage_join, runner.stage_fence, runner.join) over a shared
     {gpu, npu} elastic pool. Verifies bit-exact multiplication across all
     8 columns x 16 i32s on every single iteration.
  2. >5.5 s idle sleep (triggering Linux amdxdna runtime-PM autosuspend)
     followed by 100 post-wake iterations with bit-exact verification.
  3. Negative fail-closed test: booting the same multi-device model on a
     GPU-only server fails closed loudly instead of silently falling back.
  4. Auto GPU DPM enforced before and after; zero new amdgpu/amdxdna/MC/TDR
     kernel errors.
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HRX_SRC = Path("/home/q/Development/Scratch/loom-0.3/hrx-system")
FIXTURE_DIR = HRX_SRC / "loom/src/loom/serve/fixture/text"
DEFAULT_LOOM_SERVE = Path(
    "/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools/loom-serve/loom-serve"
)


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def read_gpu_dpm() -> str:
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        p = card / "device/power_dpm_force_performance_level"
        if p.exists():
            return p.read_text().strip()
    return "unknown"


def read_dmesg_error_count() -> int | None:
    try:
        r = subprocess.run(
            ["dmesg"], capture_output=True, text=True, timeout=5
        )
        if r.returncode != 0:
            return None
        count = 0
        for line in r.stdout.splitlines():
            lo = line.lower()
            if any(
                k in lo
                for k in (
                    "amdxdna",
                    "amdgpu",
                    "mc28",
                    "page fault",
                    "gpu reset",
                    "ring gfx",
                    "timed out",
                )
            ) and any(
                e in lo
                for e in ("err", "fail", "fault", "hung", "timeout", "reset", "mc28")
            ):
                count += 1
        return count
    except Exception:
        return None


def http_json(url: str, body: dict | None = None, timeout: float = 60.0) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def emit_pingpong_kernels(iters_per_epoch: int) -> str:
    # Build 8-column AIE2P pipeline: each column c in 0..7 reads 16 i32s from
    # A[c*64..+64] and B[c*64..+64], multiplies elementwise on core [c, 3],
    # and writes 16 i32s to C[c*64..+64].
    col_decls = []
    for c in range(8):
        col_decls.append(f"  pipeline.compose @pp_col[%c{c}](%a, %b, %out) : [index](buffer, buffer, buffer)")
    cols_ir = "\n".join(col_decls)

    return f"""// Stage 3 GPU <-> NPU 8-column ping-pong kernels.
amdgpu.target<gfx11-generic> @pp_gpu_target {{subgroup_size = 32}}
aie2p.target<array> @pp_npu_target

kernel.def target(@pp_gpu_target) @pp_gpu_reset() {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%err_buf: buffer) {{
  %origin = index.constant 0 : offset
  %v = buffer.view %err_buf[%origin] : buffer -> view<1xi32>
  %z = scalar.constant 0 : i32
  view.store %z, %v[0] : i32, view<1xi32>
  kernel.return
}}

kernel.def target(@pp_gpu_target) @pp_gpu_fill() {{
  %c1 = index.constant 1 : index
  %c128 = index.constant 128 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c128, %c1, %c1) : index
}} launch(%a_buf: buffer, %b_buf: buffer, %iter_buf: buffer) {{
  %origin = index.constant 0 : offset
  %tid = kernel.workitem.id<x> : index
  %iv = buffer.view %iter_buf[%origin] : buffer -> view<1xi32>
  %it = view.load %iv[0] : view<1xi32> -> i32
  %c1_i32 = scalar.constant 1 : i32
  %next_it = scalar.addi %it, %c1_i32 : i32
  %tid_i32 = index.cast %tid : index to i32
  %c7 = scalar.constant 7 : i32
  %c13 = scalar.constant 13 : i32
  %c5 = scalar.constant 5 : i32
  %c3 = scalar.constant 3 : i32
  %a0 = scalar.muli %next_it, %c7 : i32
  %a1 = scalar.addi %a0, %tid_i32 : i32
  %b0 = scalar.muli %next_it, %c13 : i32
  %b1 = scalar.muli %tid_i32, %c3 : i32
  %b2 = scalar.addi %b0, %b1 : i32
  %b3 = scalar.addi %b2, %c5 : i32
  %av = buffer.view %a_buf[%origin] : buffer -> view<128xi32>
  %bv = buffer.view %b_buf[%origin] : buffer -> view<128xi32>
  view.store %a1, %av[%tid] : i32, view<128xi32>
  view.store %b3, %bv[%tid] : i32, view<128xi32>
  %c0 = index.constant 0 : index
  %is0 = index.cmp eq, %tid, %c0 : index
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.if %is0 {{
    view.store %next_it, %iv[0] : i32, view<1xi32>
  }}
  kernel.return
}}

kernel.def target(@pp_gpu_target) @pp_gpu_verify() {{
  %c1 = index.constant 1 : index
  %c128 = index.constant 128 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c128, %c1, %c1) : index
}} launch(%a_buf: buffer, %b_buf: buffer, %c_buf: buffer, %err_buf: buffer) {{
  %origin = index.constant 0 : offset
  %tid = kernel.workitem.id<x> : index
  %av = buffer.view %a_buf[%origin] : buffer -> view<128xi32>
  %bv = buffer.view %b_buf[%origin] : buffer -> view<128xi32>
  %cv = buffer.view %c_buf[%origin] : buffer -> view<128xi32>
  %ev = buffer.view %err_buf[%origin] : buffer -> view<1xi32>
  %a = view.load %av[%tid] : view<128xi32> -> i32
  %b = view.load %bv[%tid] : view<128xi32> -> i32
  %c = view.load %cv[%tid] : view<128xi32> -> i32
  %exp = scalar.muli %a, %b : i32
  %bad = scalar.cmpi ne, %c, %exp : i32
  scf.if %bad {{
    %one = scalar.constant 1 : i32
    view.atomic.reduce<addi> %one, %ev[0] {{ordering = relaxed, scope = device}} : i32, view<1xi32>
  }}
  kernel.return
}}

kernel.def target(@pp_gpu_target) @pp_gpu_finalize() {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%err_buf: buffer, %outputs: buffer) {{
  %origin = index.constant 0 : offset
  %ev = buffer.view %err_buf[%origin] : buffer -> view<1xi32>
  %ov = buffer.view %outputs[%origin] : buffer -> view<1xi32>
  %errs = view.load %ev[0] : view<1xi32> -> i32
  %z = scalar.constant 0 : i32
  %tok_ok = scalar.constant 0 : i32
  %tok_bad = scalar.constant 2 : i32
  %is_ok = scalar.cmpi eq, %errs, %z : i32
  %tok = scf.select %is_ok, %tok_ok, %tok_bad : i32
  view.store %tok, %ov[0] : i32, view<1xi32>
  kernel.return
}}

pipeline.def<kernel> @pp_col(%col: index) run(%lhs: buffer, %rhs: buffer, %out: buffer) {{
  %memory = pipeline.memory<workgroup>[%col, 3] : pool
  %origin = index.constant 0 : offset
  %c64 = index.constant 64 : index
  %byte_idx = index.mul %col, %c64 : index
  %byte_off = index.cast %byte_idx : index to offset
  %storage_bytes = index.constant 64 : offset
  %capacity = index.constant 1 : index
  %lhs_storage = buffer.alloca<workgroup> pool(%memory) align(64) %storage_bytes : buffer
  %lhs_slots = buffer.view %lhs_storage[%origin] : buffer -> view<1x16xi32>
  %lhs_records = channel.bind<fifo> %lhs_slots, %capacity : view<1x16xi32>, index -> channel<tile<16xi32>>
  %rhs_storage = buffer.alloca<workgroup> pool(%memory) align(64) %storage_bytes : buffer
  %rhs_slots = buffer.view %rhs_storage[%origin] : buffer -> view<1x16xi32>
  %rhs_records = channel.bind<fifo> %rhs_slots, %capacity : view<1x16xi32>, index -> channel<tile<16xi32>>
  %out_storage = buffer.alloca<workgroup> pool(%memory) align(64) %storage_bytes : buffer
  %out_slots = buffer.view %out_storage[%origin] : buffer -> view<1x16xi32>
  %out_records = channel.bind<fifo> %out_slots, %capacity : view<1x16xi32>, index -> channel<tile<16xi32>>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c16 = index.constant 16 : index
  pipeline.strand workers([%col, 2], [1, 1], [1, 1]) {{
    %lhs_ext = buffer.view %lhs[%byte_off] : buffer -> view<16xi32>
    %lw, %ld = channel.reserve %lhs_records : channel<tile<16xi32>> -> (write<tile<16xi32>>, view<16xi32>)
    %li = kernel.async.copy %lhs_ext to %ld {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<16xi32> to view<16xi32> -> kernel.async.token
    %lg = kernel.async.group %li : kernel.async.token -> kernel.async.group
    kernel.async.wait %lg {{newer_groups = 0}} : kernel.async.group
    channel.publish %lw : write<tile<16xi32>>
    %rhs_ext = buffer.view %rhs[%byte_off] : buffer -> view<16xi32>
    %rw, %rd = channel.reserve %rhs_records : channel<tile<16xi32>> -> (write<tile<16xi32>>, view<16xi32>)
    %ri = kernel.async.copy %rhs_ext to %rd {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<16xi32> to view<16xi32> -> kernel.async.token
    %rg = kernel.async.group %ri : kernel.async.token -> kernel.async.group
    kernel.async.wait %rg {{newer_groups = 0}} : kernel.async.group
    channel.publish %rw : write<tile<16xi32>>
    %or, %os = channel.acquire %out_records : channel<tile<16xi32>> -> (read<tile<16xi32>>, view<16xi32>)
    %out_ext = buffer.view %out[%byte_off] : buffer -> view<16xi32>
    %eg = kernel.async.copy %os to %out_ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<16xi32> to view<16xi32> -> kernel.async.token
    %og = kernel.async.group %eg : kernel.async.token -> kernel.async.group
    kernel.async.wait %og {{newer_groups = 0}} : kernel.async.group
    channel.release %or : read<tile<16xi32>>
  }}
  pipeline.strand workers([%col, 3], [1, 1], [1, 1]) {{
    %lr, %ls = channel.acquire %lhs_records : channel<tile<16xi32>> -> (read<tile<16xi32>>, view<16xi32>)
    %rr, %rs = channel.acquire %rhs_records : channel<tile<16xi32>> -> (read<tile<16xi32>>, view<16xi32>)
    %ow, %od = channel.reserve %out_records : channel<tile<16xi32>> -> (write<tile<16xi32>>, view<16xi32>)
    scf.for %i = [%c0 to %c16 step %c1] {{
      %lv = view.load %ls[%i] : view<16xi32> -> i32
      %rv = view.load %rs[%i] : view<16xi32> -> i32
      %p = scalar.muli %lv, %rv : i32
      view.store %p, %od[%i] : i32, view<16xi32>
    }}
    channel.publish %ow : write<tile<16xi32>>
    channel.release %rr : read<tile<16xi32>>
    channel.release %lr : read<tile<16xi32>>
  }}
}}

pipeline.def<kernel> public retain target(@pp_npu_target) @pp_npu_mul8() run(%lhs_arg: buffer, %rhs_arg: buffer, %out_arg: buffer) {{
  %a0, %b0, %c0_b = buffer.assume.noalias %lhs_arg, %rhs_arg, %out_arg : buffer, buffer, buffer
  %a, %b, %out = buffer.assume.alignment %a0, %b0, %c0_b {{minimum_alignment = 64}} : buffer, buffer, buffer
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c7 = index.constant 7 : index
{cols_ir}
}}
"""


def build_test_model(work: Path, iters_per_epoch: int) -> Path:
    for fn in ("advance.loom", "sequence.loom", "storage.loom", "tokenizer.json"):
        shutil.copy2(FIXTURE_DIR / fn, work / fn)
    # Write weights.loom policy (copied from fixture if present, else minimal).
    weights_policy = FIXTURE_DIR / "weights.loom"
    if weights_policy.exists():
        shutil.copy2(weights_policy, work / "weights.loom")
    else:
        # Check parent fixture dirs
        found = list((HRX_SRC / "loom/src/loom/serve/fixture").rglob("weights.loom"))
        if found:
            shutil.copy2(found[0], work / "weights.loom")

    # Write minimal 1-scalar weights.safetensors matching advance.loom
    # Check what key advance.loom requests!
    adv_text = (work / "advance.loom").read_text()
    import re
    m = re.search(r'command\.parameter\s+[^,]+,\s*"([^"]+)"', adv_text)
    key = m.group(1) if m else "bias"
    meta = {key: {"dtype": "I32", "shape": [1], "data_offsets": [0, 4]}}
    hdr = json.dumps(meta, separators=(",", ":")).encode()
    hdr += b" " * (-len(hdr) % 8)
    (work / "weights.safetensors").write_bytes(
        struct.pack("<Q", len(hdr)) + hdr + struct.pack("<i", 1)
    )

    (work / "pingpong.loom").write_text(emit_pingpong_kernels(iters_per_epoch))

    # Patch prepare.loom: declare 5 shared buffers (A, B, C, iter, err) and
    # 5 ping-pong stages (4 GPU dispatches + 1 NPU 8-col dispatch via stage_device).
    prep_src = (FIXTURE_DIR / "prepare.loom").read_text()
    prep_src = prep_src.replace(
        'func.decl import("prepare") @dispatch(%root: buffer, %tag: i64) -> (i32)',
        'func.decl import("prepare") @dispatch(%root: buffer, %tag: i64) -> (i32)\n'
        'func.decl import("prepare") @stage_device(%stage: i32, %device: buffer)\n'
        'func.decl import("prepare") @storage(%bytes: i64, %alignment: i64) -> (i32)',
    )
    prep_src = prep_src.replace(
        "%state_bytes = index.constant 136 : offset\n"
        "  %state = buffer.alloca<private> align(8) %state_bytes : buffer\n"
        "  %state_view = buffer.view %state[%origin] : buffer -> view<3xi32>\n"
        "  view.store %stage, %state_view[0] : i32, view<3xi32>\n"
        "  view.store %media_stage, %state_view[1] : i32, view<3xi32>\n"
        "  view.store %select_stage, %state_view[2] : i32, view<3xi32>",
        """%pp_bytes = scalar.constant 512 : i64
  %pp_align = scalar.constant 64 : i64
  %s_a = func.call @storage(%pp_bytes, %pp_align) : (i64, i64) -> (i32)
  %s_b = func.call @storage(%pp_bytes, %pp_align) : (i64, i64) -> (i32)
  %s_c = func.call @storage(%pp_bytes, %pp_align) : (i64, i64) -> (i32)
  %s_it = func.call @storage(%pp_align, %pp_align) : (i64, i64) -> (i32)
  %s_er = func.call @storage(%pp_align, %pp_align) : (i64, i64) -> (i32)
  %r_reset = buffer.constant utf8("pp_gpu_reset") : buffer
  %st_reset = func.call @dispatch(%r_reset, %c0_i64) : (buffer, i64) -> (i32)
  %r_fill = buffer.constant utf8("pp_gpu_fill") : buffer
  %st_fill = func.call @dispatch(%r_fill, %c0_i64) : (buffer, i64) -> (i32)
  %r_npu = buffer.constant utf8("pp_npu_mul8") : buffer
  %st_npu = func.call @dispatch(%r_npu, %c0_i64) : (buffer, i64) -> (i32)
  %npu_dev = buffer.constant utf8("npu") : buffer
  func.call @stage_device(%st_npu, %npu_dev) : (i32, buffer)
  %r_verify = buffer.constant utf8("pp_gpu_verify") : buffer
  %st_verify = func.call @dispatch(%r_verify, %c0_i64) : (buffer, i64) -> (i32)
  %r_fin = buffer.constant utf8("pp_gpu_finalize") : buffer
  %st_fin = func.call @dispatch(%r_fin, %c0_i64) : (buffer, i64) -> (i32)
  %state_bytes = index.constant 160 : offset
  %state = buffer.alloca<private> align(8) %state_bytes : buffer
  %state_view = buffer.view %state[%origin] : buffer -> view<3xi32>
  view.store %stage, %state_view[0] : i32, view<3xi32>
  view.store %media_stage, %state_view[1] : i32, view<3xi32>
  view.store %select_stage, %state_view[2] : i32, view<3xi32>
  %pp_off = index.constant 136 : offset
  %pp_view = buffer.view %state[%pp_off] : buffer -> view<5xi32>
  view.store %st_reset, %pp_view[0] : i32, view<5xi32>
  view.store %st_fill, %pp_view[1] : i32, view<5xi32>
  view.store %st_npu, %pp_view[2] : i32, view<5xi32>
  view.store %st_verify, %pp_view[3] : i32, view<5xi32>
  view.store %st_fin, %pp_view[4] : i32, view<5xi32>""",
    )
    (work / "prepare.loom").write_text(prep_src)

    # Patch control.loom: in @epoch, execute iters_per_epoch chained
    # GPU -> NPU -> GPU ping-pong rounds via HAL fences with zero CPU wait!
    ctrl_src = (FIXTURE_DIR / "control.loom").read_text()
    ctrl_src = ctrl_src.replace(
        'type.decl import("hal", "buffer") @HalBuffer',
        'type.decl import("hal", "buffer") @HalBuffer\n'
        'type.decl import("hal", "fence") @HalFence\n'
        'func.decl import("storage", "buffer") @pp_stored_buffer(%ordinal: i32) -> (ref<@HalBuffer>)\n'
        'func.decl import("runner") @execute_1(%stage: i32, %b0: ptr<@HalBuffer>) -> (i64)\n'
        'func.decl import("runner") @execute_2(%stage: i32, %b0: ptr<@HalBuffer>, %b1: ptr<@HalBuffer>) -> (i64)\n'
        'func.decl import("runner") @execute_3(%stage: i32, %b0: ptr<@HalBuffer>, %b1: ptr<@HalBuffer>, %b2: ptr<@HalBuffer>) -> (i64)\n'
        'func.decl import("runner") @execute_4(%stage: i32, %b0: ptr<@HalBuffer>, %b1: ptr<@HalBuffer>, %b2: ptr<@HalBuffer>, %b3: ptr<@HalBuffer>) -> (i64)\n'
        'func.decl import("runner", "fence") @pp_fence(%work: i64) -> (ref<@HalFence>)\n'
        'func.decl import("runner", "join") @pp_join(%fence: ptr<@HalFence>)\n'
        'func.decl import("runner", "stage_fence") @pp_stage_fence(%stage: i32, %work: i64) -> (ref<@HalFence>)\n'
        'func.decl import("runner", "stage_join") @pp_stage_join(%stage: i32, %fence: ptr<@HalFence>)',
    )
    old_epoch_body = """  %origin = index.constant 0 : offset
  %view = buffer.view %control_state[%origin] : buffer -> view<3xi32>
  %text_stage = view.load %view[0] : view<3xi32> -> i32
  %media_stage = view.load %view[1] : view<3xi32> -> i32
  %media_count = scalar.addi %first_media_count, %next_media_count : i32
  %c0 = scalar.constant 0 : i32
  %has_media = scalar.cmpi ne, %media_count, %c0 : i32
  %stage = scf.select %has_media, %media_stage, %text_stage : i32
  %consumed = func.call @execute_6(%stage, %residual, %metadata, %origins, %state, %tokens, %outputs) : (i32, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>) -> (i64)
  %completion = scf.if %has_media -> (i64) {
    %select = view.load %view[2] : view<3xi32> -> i32
    %selected = func.call @execute_5(%select, %residual, %metadata, %origins, %state, %outputs) : (i32, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>) -> (i64)
    scf.yield %selected : i64
  } else {
    scf.yield %consumed : i64
  }"""

    new_epoch_body = f"""  %pp_off = index.constant 136 : offset
  %view = buffer.view %control_state[%pp_off] : buffer -> view<5xi32>
  %st_reset = view.load %view[0] : view<5xi32> -> i32
  %st_fill = view.load %view[1] : view<5xi32> -> i32
  %st_npu = view.load %view[2] : view<5xi32> -> i32
  %st_verify = view.load %view[3] : view<5xi32> -> i32
  %st_fin = view.load %view[4] : view<5xi32> -> i32
  %c0 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c2_i32 = scalar.constant 2 : i32
  %c3_i32 = scalar.constant 3 : i32
  %c4_i32 = scalar.constant 4 : i32
  %own_a = func.call @pp_stored_buffer(%c0) : (i32) -> (ref<@HalBuffer>)
  %own_b = func.call @pp_stored_buffer(%c1_i32) : (i32) -> (ref<@HalBuffer>)
  %own_c = func.call @pp_stored_buffer(%c2_i32) : (i32) -> (ref<@HalBuffer>)
  %own_it = func.call @pp_stored_buffer(%c3_i32) : (i32) -> (ref<@HalBuffer>)
  %own_er = func.call @pp_stored_buffer(%c4_i32) : (i32) -> (ref<@HalBuffer>)
  %pa = ref.borrow %own_a : ref<@HalBuffer> -> ptr<@HalBuffer>
  %pb = ref.borrow %own_b : ref<@HalBuffer> -> ptr<@HalBuffer>
  %pc = ref.borrow %own_c : ref<@HalBuffer> -> ptr<@HalBuffer>
  %pit = ref.borrow %own_it : ref<@HalBuffer> -> ptr<@HalBuffer>
  %per = ref.borrow %own_er : ref<@HalBuffer> -> ptr<@HalBuffer>
  %r0 = func.call @execute_1(%st_reset, %per) : (i32, ptr<@HalBuffer>) -> (i64)
  %i0 = index.constant 0 : index
  %i1 = index.constant 1 : index
  %in = index.constant {iters_per_epoch} : index
  scf.for %iter = [%i0 to %in step %i1] {{
    %gv1 = func.call @execute_3(%st_fill, %pa, %pb, %pit) : (i32, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>) -> (i64)
    %gf1 = func.call @pp_fence(%gv1) : (i64) -> (ref<@HalFence>)
    %pgf1 = ref.borrow %gf1 : ref<@HalFence> -> ptr<@HalFence>
    func.call @pp_stage_join(%st_npu, %pgf1) : (i32, ptr<@HalFence>)
    ref.release %gf1 : ref<@HalFence>
    %nv1 = func.call @execute_3(%st_npu, %pa, %pb, %pc) : (i32, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>) -> (i64)
    %nf1 = func.call @pp_stage_fence(%st_npu, %nv1) : (i32, i64) -> (ref<@HalFence>)
    %pnf1 = ref.borrow %nf1 : ref<@HalFence> -> ptr<@HalFence>
    func.call @pp_join(%pnf1) : (ptr<@HalFence>)
    ref.release %nf1 : ref<@HalFence>
    %gv2 = func.call @execute_4(%st_verify, %pa, %pb, %pc, %per) : (i32, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>) -> (i64)
  }}
  %completion = func.call @execute_2(%st_fin, %per, %outputs) : (i32, ptr<@HalBuffer>, ptr<@HalBuffer>) -> (i64)
  ref.release %own_er : ref<@HalBuffer>
  ref.release %own_it : ref<@HalBuffer>
  ref.release %own_c : ref<@HalBuffer>
  ref.release %own_b : ref<@HalBuffer>
  ref.release %own_a : ref<@HalBuffer>"""

    assert old_epoch_body in ctrl_src, "fixture control.loom epoch body changed"
    ctrl_src = ctrl_src.replace(old_epoch_body, new_epoch_body)
    (work / "control.loom").write_text(ctrl_src)

    model_doc = {
        "name": "pingpong",
        "device": "gpu",
        "pool": "shared",
        "definition": {
            "kind": "text",
            "prepare": "prepare.loom",
            "control": "control.loom",
            "sources": [
                "advance.loom",
                "sequence.loom",
                "storage.loom",
                "pingpong.loom",
            ],
            "weights": "weights.safetensors",
            "tokenizer": "tokenizer.json",
            "rows": 2,
            "context_capacity": 64,
            "prefill_capacity": 16,
            "max_tokens": 1,
        },
    }
    deploy_path = work / "deploy.json"
    deploy_path.write_text(json.dumps(model_doc, indent=2))
    return deploy_path


def wait_status(port: int, timeout_s: float = 30.0) -> tuple[str, dict]:
    deadline = time.monotonic() + timeout_s
    last = {}
    while time.monotonic() < deadline:
        try:
            code, data = http_json(f"http://127.0.0.1:{port}/v1/status", timeout=5.0)
            if code == 200 and data.get("data"):
                loom = data["data"][0].get("loom", {})
                reg = loom.get("registration", "")
                last = loom
                if reg in ("ready", "failed"):
                    return reg, loom
        except Exception:
            pass
        time.sleep(0.2)
    return "timeout", last


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--loom-serve", type=Path, default=DEFAULT_LOOM_SERVE)
    parser.add_argument("--iters-per-epoch", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--idle-seconds", type=float, default=5.5)
    parser.add_argument("--post-wake-rounds", type=int, default=1)
    args = parser.parse_args()

    if not args.loom_serve.exists():
        print(f"FAIL: loom-serve not found at {args.loom_serve}", file=sys.stderr)
        return 1

    dpm_before = read_gpu_dpm()
    if dpm_before != "auto":
        print(f"FAIL: GPU DPM before test is '{dpm_before}', expected 'auto'", file=sys.stderr)
        return 1
    dmesg_before = read_dmesg_error_count()

    with tempfile.TemporaryDirectory(prefix="yah_stage3_pp_") as td:
        work = Path(td)
        deploy = build_test_model(work, args.iters_per_epoch)

        devices_path = work / "devices.json"
        devices_path.write_text(
            json.dumps(
                {
                    "devices": {
                        "gpu": {"uri": "rdna://0"},
                        "npu": {"uri": "xdna://0?columns=8"},
                    },
                    "pools": {"shared": {"devices": ["gpu", "npu"]}},
                },
                indent=2,
            )
        )

        # --- Test 1 & 2: 1,000 ping-pongs + >5.5s autosuspend sleep + post-wake ---
        port = pick_free_port()
        log_path = work / "server.log"
        log_f = log_path.open("w")
        proc = subprocess.Popen(
            [
                str(args.loom_serve),
                f"--devices={devices_path}",
                f"--model={deploy}",
                f"--listen=127.0.0.1:{port}",
            ],
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
        try:
            phase, info = wait_status(port, timeout_s=45.0)
            if phase != "ready":
                print(f"FAIL: server did not reach ready (phase={phase}): {info}", file=sys.stderr)
                log_f.flush()
                print(log_path.read_text(), file=sys.stderr)
                return 1
            print(f"[stage3] server ready on port {port} (gpu=rdna://0, npu=xdna://0?columns=8)")

            total_iters = args.rounds * args.iters_per_epoch
            t0 = time.perf_counter()
            for r in range(args.rounds):
                code, resp = http_json(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    {
                        "model": "pingpong",
                        "messages": [{"role": "user", "content": "a"}],
                        "max_tokens": 1,
                        "temperature": 0,
                    },
                )
                if code != 200:
                    print(f"FAIL: round {r} HTTP {code}: {resp}", file=sys.stderr)
                    return 1
                tok = resp["choices"][0]["message"]["content"]
                if tok != "a":
                    print(
                        f"FAIL: round {r} GPU verify mismatch! got {tok!r}, expected 'a'",
                        file=sys.stderr,
                    )
                    return 1
            dt = time.perf_counter() - t0
            us_per_iter = (dt * 1e6) / total_iters
            print(
                f"[stage3] PASS {total_iters} GPU->NPU(8-col)->GPU ping-pong iterations "
                f"in {dt:.3f}s ({us_per_iter:.1f} us/iter), bit-exact!"
            )

            print(f"[stage3] sleeping {args.idle_seconds:.1f}s to trigger NPU autosuspend...")
            time.sleep(args.idle_seconds)

            post_iters = args.post_wake_rounds * args.iters_per_epoch
            t1 = time.perf_counter()
            for r in range(args.post_wake_rounds):
                code, resp = http_json(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    {
                        "model": "pingpong",
                        "messages": [{"role": "user", "content": "b"}],
                        "max_tokens": 1,
                        "temperature": 0,
                    },
                )
                if code != 200:
                    print(f"FAIL: post-wake round {r} HTTP {code}: {resp}", file=sys.stderr)
                    return 1
                tok = resp["choices"][0]["message"]["content"]
                if tok != "a":
                    print(
                        f"FAIL: post-wake round {r} GPU verify mismatch! got {tok!r}",
                        file=sys.stderr,
                    )
                    return 1
            dt1 = time.perf_counter() - t1
            print(
                f"[stage3] PASS {post_iters} post-autosuspend iterations "
                f"in {dt1:.3f}s ({(dt1 * 1e6) / post_iters:.1f} us/iter), bit-exact!"
            )
        except Exception as exc:
            print(f"[stage3] exception: {exc}", file=sys.stderr)
            try:
                _, st = http_json(f"http://127.0.0.1:{port}/v1/status", timeout=5.0)
                print(f"[stage3] status after error: {json.dumps(st)[:2000]}", file=sys.stderr)
            except Exception as e2:
                print(f"[stage3] status fetch failed: {e2}", file=sys.stderr)
            log_f.flush()
            print(f"[stage3] server.log:\n{log_path.read_text()}", file=sys.stderr)
            return 1
        finally:
            if proc.poll() is not None:
                log_f.flush()
                print(f"[stage3] server exited early rc={proc.returncode}:\n{log_path.read_text()}", file=sys.stderr)
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            log_f.close()

        # --- Test 3: Negative fail-closed check (missing peer device) ---
        deploy_gpu_only = json.loads(deploy.read_text())
        del deploy_gpu_only["device"]
        del deploy_gpu_only["pool"]
        deploy_gpu_only_path = work / "deploy_gpu_only.json"
        deploy_gpu_only_path.write_text(json.dumps(deploy_gpu_only, indent=2))
        port2 = pick_free_port()
        log2 = (work / "server_neg.log").open("w")
        proc2 = subprocess.Popen(
            [
                str(args.loom_serve),
                "--device=rdna://0",
                f"--model={deploy_gpu_only_path}",
                f"--listen=127.0.0.1:{port2}",
            ],
            stdout=log2,
            stderr=subprocess.STDOUT,
        )
        try:
            phase2, info2 = wait_status(port2, timeout_s=20.0)
            err_msg = info2.get("error", {}).get("message", "")
            if phase2 != "failed" or "unknown peer device 'npu'" not in err_msg:
                print(
                    f"FAIL: negative test did not fail closed properly: phase={phase2} err={err_msg!r}",
                    file=sys.stderr,
                )
                return 1
            print(f"[stage3] PASS negative fail-closed check: {err_msg}")
        except Exception as exc:
            print(f"[stage3] negative test exception: {exc}", file=sys.stderr)
            log2.flush()
            print(f"[stage3] server_neg.log:\n{(work / 'server_neg.log').read_text()}", file=sys.stderr)
            return 1
        finally:
            proc2.terminate()
            try:
                proc2.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc2.kill()
                proc2.wait()
            log2.close()

    dpm_after = read_gpu_dpm()
    if dpm_after != "auto":
        print(f"FAIL: GPU DPM after test is '{dpm_after}', expected 'auto'", file=sys.stderr)
        return 1
    dmesg_after = read_dmesg_error_count()
    if dmesg_before is not None and dmesg_after is not None and dmesg_after > dmesg_before:
        print(
            f"FAIL: dmesg error count increased ({dmesg_before} -> {dmesg_after})",
            file=sys.stderr,
        )
        return 1

    print(
        f"[stage3] ALL CHECKS PASSED (DPM={dpm_after}, "
        f"dmesg_err_delta={0 if dmesg_before is not None and dmesg_after is not None else 'n/a'})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
