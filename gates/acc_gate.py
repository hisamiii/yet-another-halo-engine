#!/usr/bin/env python3
"""Fail-closed logits & hidden-state accuracy gate.

Computes exact f64 log-softmax KL divergence (ref || cand), p99.9 KL, top-1
flips (excluding ties within margin), |ln(PPL_cand / PPL_ref)|, and optional
hidden-state cosine similarity. Never swallows NaN/Inf, never skips missing
windows, and exits 1 on any violation.

Thresholds follow yah's calibrated tiers (plus explicit L0 8K and >=10K support).
"""
import argparse
import json
import math
import os
import sys

import numpy as np


def log_softmax_f64(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64, copy=False)
    m = x64.max(axis=-1, keepdims=True)
    shifted = x64 - m
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def compare_logits(ref: np.ndarray, cand: np.ndarray, tokens: np.ndarray | None, tie: float) -> dict:
    if ref.shape != cand.shape or ref.ndim != 2 or ref.shape[0] == 0:
        raise ValueError(f"shape mismatch or empty: ref={ref.shape} cand={cand.shape}")
    if not np.all(np.isfinite(ref)):
        raise ValueError("non-finite values in reference logits")
    if not np.all(np.isfinite(cand)):
        raise ValueError("non-finite values in candidate logits")

    lref = log_softmax_f64(ref)
    lcand = log_softmax_f64(cand)
    pref = np.exp(lref)
    kl = np.sum(pref * (lref - lcand), axis=-1)
    if not np.all(np.isfinite(kl)):
        raise ValueError("non-finite KL")

    # Top-1 flips outside tie margin (gap between top-1 and top-2 ref logits > tie)
    ref_top2 = np.partition(ref, -2, axis=-1)[:, -2:]
    ref_gap = ref_top2[:, 1] - ref_top2[:, 0]
    ref_arg = np.argmax(ref, axis=-1)
    cand_arg = np.argmax(cand, axis=-1)
    flips = int(np.sum((ref_arg != cand_arg) & (ref_gap > tie)))
    raw_flips = int(np.sum(ref_arg != cand_arg))

    ln_ppl_ratio = 0.0
    if tokens is not None:
        if tokens.shape[0] != ref.shape[0]:
            raise ValueError(f"target token count {tokens.shape[0]} != logit rows {ref.shape[0]}")
        idx = np.arange(ref.shape[0])
        nll_ref = -float(lref[idx, tokens].mean())
        nll_cand = -float(lcand[idx, tokens].mean())
        ln_ppl_ratio = nll_cand - nll_ref

    return {
        "rows": int(ref.shape[0]),
        "kl_mean": float(kl.mean()),
        "kl_p999": float(np.quantile(kl, 0.999)),
        "kl_max": float(kl.max()),
        "flips": flips,
        "raw_flips": raw_flips,
        "abs_ln_ppl_ratio": abs(ln_ppl_ratio),
        "ln_ppl_ratio": ln_ppl_ratio,
    }


def load_logits(path: str, vocab: int) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.float32)
    if arr.size == 0 or arr.size % vocab != 0:
        raise ValueError(f"{path}: size {arr.size} not a positive multiple of vocab {vocab}")
    return arr.reshape(-1, vocab)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--cand-dir", required=True)
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--windows", default="00,01,02,03,04,05,06,07,08,09,10,11,12,13,14,15,L0")
    ap.add_argument("--kl-mean-max", type=float, default=2e-6)
    ap.add_argument("--kl-p999-max", type=float, default=2e-4)
    ap.add_argument("--flips-max", type=int, default=0)
    ap.add_argument("--abs-ln-ppl-max", type=float, default=1e-4)
    ap.add_argument("--tie", type=float, default=0.1)
    ap.add_argument("--hidden-cos-min", type=float, default=None)
    args = ap.parse_args()

    wins = [w.strip() for w in args.windows.split(",") if w.strip()]
    if not wins:
        print("acc_gate: FAIL empty window list")
        return 1

    all_kl = []
    total_flips = 0
    worst_ppl = 0.0
    worst_cos = 1.0
    failed = False

    for w in wins:
        ref_path = os.path.join(args.ref_dir, f"{w}.logits")
        cand_path = os.path.join(args.cand_dir, f"{w}.logits")
        if not os.path.exists(ref_path) or not os.path.exists(cand_path):
            print(f"FAIL window {w}: missing logits ({ref_path} / {cand_path})")
            failed = True
            continue
        ref = load_logits(ref_path, args.vocab)
        cand = load_logits(cand_path, args.vocab)
        tok_path = os.path.join(args.ref_dir, f"{w}.targets.u32")
        toks = np.fromfile(tok_path, dtype=np.uint32) if os.path.exists(tok_path) else None
        try:
            m = compare_logits(ref, cand, toks, args.tie)
        except ValueError as e:
            print(f"FAIL window {w}: {e}")
            failed = True
            continue

        cos_str = ""
        if args.hidden_cos_min is not None:
            rh = os.path.join(args.ref_dir, f"{w}.hidden")
            ch = os.path.join(args.cand_dir, f"{w}.hidden")
            if not os.path.exists(rh) or not os.path.exists(ch):
                print(f"FAIL window {w}: missing hidden files")
                failed = True
                continue
            a = np.fromfile(rh, dtype=np.float32).astype(np.float64)
            b = np.fromfile(ch, dtype=np.float32).astype(np.float64)
            if a.shape != b.shape or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                print(f"FAIL window {w}: hidden shape/finite error")
                failed = True
                continue
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
            worst_cos = min(worst_cos, cos)
            cos_str = f"  cos={cos:.6f}"
            if cos < args.hidden_cos_min:
                failed = True

        # Recompute per-row KL for pooled p99.9
        lref, lcand = log_softmax_f64(ref), log_softmax_f64(cand)
        all_kl.append(np.sum(np.exp(lref) * (lref - lcand), axis=-1))
        total_flips += m["flips"]
        worst_ppl = max(worst_ppl, m["abs_ln_ppl_ratio"])
        print(
            f"win {w:4s} rows={m['rows']:4d} kl_mean={m['kl_mean']:.3e} "
            f"kl_p999={m['kl_p999']:.3e} flips={m['flips']} (raw={m['raw_flips']}) "
            f"dlnPPL={m['ln_ppl_ratio']:+.3e}{cos_str}"
        )

    if not all_kl:
        print("acc_gate: FAIL no windows evaluated")
        return 1

    pooled = np.concatenate(all_kl)
    mean_kl = float(pooled.mean())
    p999_kl = float(np.quantile(pooled, 0.999))
    checks = [
        ("kl_mean", mean_kl <= args.kl_mean_max, f"{mean_kl:.3e} <= {args.kl_mean_max:.3e}"),
        ("kl_p999", p999_kl <= args.kl_p999_max, f"{p999_kl:.3e} <= {args.kl_p999_max:.3e}"),
        ("flips", total_flips <= args.flips_max, f"{total_flips} <= {args.flips_max}"),
        ("abs_ln_ppl", worst_ppl <= args.abs_ln_ppl_max, f"{worst_ppl:.3e} <= {args.abs_ln_ppl_max:.3e}"),
    ]
    if args.hidden_cos_min is not None:
        checks.append(("hidden_cos", worst_cos >= args.hidden_cos_min, f"{worst_cos:.6f} >= {args.hidden_cos_min:.6f}"))

    for name, ok, desc in checks:
        if not ok:
            failed = True
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:12s}: {desc}")

    summary = {
        "pass": not failed,
        "windows": wins,
        "kl_mean": mean_kl,
        "kl_p999": p999_kl,
        "flips": total_flips,
        "abs_ln_ppl_max": worst_ppl,
        "worst_cos": worst_cos if args.hidden_cos_min is not None else None,
    }
    print("SUMMARY:", json.dumps(summary))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
