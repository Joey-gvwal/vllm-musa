# SPDX-License-Identifier: Apache-2.0
"""Cold-cache A/B microbenchmark for DeepSeek-V4.1 shifted mHC on MUSA S5000.

Compares the decomposed MUSA delayed mHC seam (`VLLM_MUSA_USE_MEGA_MHC=0`)
against MATE `mega_mhc` across DeepSeek-V4.1 production token counts
(`H = 5120`, `hc_mult = 4`, `sinkhorn_repeat = 20`) with mandatory 8 GB L2
cache flushing and interleaved A/B timing.
"""

from __future__ import annotations

import argparse
import os
import statistics
from collections.abc import Callable

import torch
import torchada  # noqa: F401

import vllm_musa.deepseek_v4_mhc as mhc

S5000_PEAK_BW_GBPS = 1600.0
DEFAULT_TOKENS = (
    1,
    4,
    5,
    8,
    12,
    13,
    16,
    20,
    32,
    40,
    64,
    128,
    256,
    257,
    512,
    1024,
    4096,
)


def _seam_bytes_and_flops(
    tokens: int, hidden: int = 5120, hc_mult: int = 4
) -> tuple[int, int]:
    """Logical external I/O bytes and FLOPs of one shifted mHC seam."""
    mix_cols = hc_mult * (hc_mult + 2)
    # Read: x [T,H] + residual [T,4,H] + prev/post/comb + fn [24,4H] + norm_w [H]
    # Write: new_residual [T,4,H] + y_bf16 [T,H] + next_prev/post/comb
    read_bytes = (
        tokens * hidden * 2
        + tokens * hc_mult * hidden * 2
        + tokens * (hc_mult + hc_mult + hc_mult * hc_mult) * 4
        + mix_cols * hc_mult * hidden * 4
        + hidden * 2
    )
    write_bytes = (
        tokens * hc_mult * hidden * 2
        + tokens * hidden * 2
        + tokens * (hc_mult + hc_mult + hc_mult * hc_mult) * 4
    )
    # Post mix + collapse + RMSNorm + prenorm projection (2 * T * 24 * 4H)
    flops = (
        tokens * hc_mult * hidden * 10
        + tokens * hidden * 12
        + 2 * tokens * mix_cols * (hc_mult * hidden)
    )
    return read_bytes + write_bytes, flops


def _interleaved_cold_ab_us(
    fn_a: Callable[[], object],
    fn_b: Callable[[], object],
    flush_buf: torch.Tensor,
    *,
    warmup: int = 5,
    iters: int = 21,
) -> tuple[float, float]:
    """Run interleaved cold-L2 A/B event timings and return median microseconds."""
    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.musa.synchronize()

    a_ms: list[float] = []
    b_ms: list[float] = []
    for step in range(iters):
        pairs = (
            ((fn_a, a_ms), (fn_b, b_ms))
            if step % 2 == 0
            else ((fn_b, b_ms), (fn_a, a_ms))
        )
        for runner, sink in pairs:
            flush_buf.zero_()
            start = torch.musa.Event(enable_timing=True)
            end = torch.musa.Event(enable_timing=True)
            start.record()
            runner()
            end.record()
            torch.musa.synchronize()
            sink.append(float(start.elapsed_time(end)))

    return float(statistics.median(a_ms)) * 1000.0, float(
        statistics.median(b_ms)
    ) * 1000.0


def _make_seam_inputs(tokens: int, hidden: int, device: torch.device):
    gen = torch.Generator().manual_seed(1000 + tokens)
    x = (torch.randn(tokens, hidden, generator=gen) * 0.2).to(device, torch.bfloat16)
    residual = (torch.randn(tokens, 4, hidden, generator=gen) * 0.2).to(
        device, torch.bfloat16
    )
    post = (torch.sigmoid(torch.randn(tokens, 4, 1, generator=gen)) * 2.0).to(device)
    comb = torch.softmax(torch.randn(tokens, 4, 4, generator=gen), dim=-1).to(device)
    fn = (torch.randn(24, 4 * hidden, generator=gen) * 0.01).to(device)
    scales = torch.tensor([0.25, 0.5, 0.75], device=device, dtype=torch.float32)
    bases = (torch.randn(24, generator=gen) * 0.1).to(device)
    pre_mix = torch.sigmoid(torch.randn(tokens, 4, generator=gen)).to(device)
    norm_w = (torch.rand(hidden, generator=gen) + 0.5).to(device, torch.bfloat16)
    args = (x, residual, post, comb, fn, scales, bases, 1e-6, 1e-5, 1e-6, 2.0, 20)
    kwargs = dict(pre_mix=pre_mix, norm_weight=norm_w, norm_eps=1e-6, capture_aux=False)
    return args, kwargs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=list(DEFAULT_TOKENS),
        help="Token counts to sweep.",
    )
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--iters", type=int, default=21)
    parser.add_argument("--flush-gb", type=float, default=8.0)
    args = parser.parse_args()

    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        raise RuntimeError("MUSA device is required to run bench_dsv41_mega_mhc.py")
    if mhc._resolve_mate_mega_mhc() is None:
        raise RuntimeError("Installed MATE does not expose mega_mhc")

    device = torch.device("musa")
    flush_elems = int((args.flush_gb * 1e9) // 4)
    flush_buf = torch.empty((flush_elems,), dtype=torch.int32, device=device)

    header = (
        f"{'Tokens':>7s} {'Decomp(us)':>12s} {'MegaMHC(us)':>12s} "
        f"{'Speedup':>9s} {'Mega GB/s':>10s} {'%PeakBW':>8s} {'MaxDiff(y)':>11s}"
    )
    dev_name = torch.musa.get_device_name(0)
    print(
        f"Device: {dev_name} | H={args.hidden}, hc_mult=4, "
        f"cold L2={args.flush_gb:.1f} GB"
    )
    print(header)
    print("-" * len(header))

    for tokens in args.tokens:
        call_args, call_kwargs = _make_seam_inputs(tokens, args.hidden, device)

        def run_decomposed(a=call_args, kw=call_kwargs):
            os.environ["VLLM_MUSA_USE_MEGA_MHC"] = "0"
            return mhc.mhc_fused_post_pre_delayed_musa(*a, **kw)

        def run_mega(a=call_args, kw=call_kwargs):
            os.environ["VLLM_MUSA_USE_MEGA_MHC"] = "1"
            os.environ["VLLM_MUSA_MEGA_MHC_MIN_TOKENS"] = "1"
            return mhc.mhc_fused_post_pre_delayed_musa(*a, **kw)

        ref_out = run_decomposed()
        got_out = run_mega()
        torch.musa.synchronize()
        for tensor in got_out[:5]:
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                raise RuntimeError(f"NaN/Inf detected in mega_mhc output at T={tokens}")
        max_y_diff = float((got_out[3].float() - ref_out[3].float()).abs().max().item())

        decomp_us, mega_us = _interleaved_cold_ab_us(
            run_decomposed,
            run_mega,
            flush_buf,
            iters=args.iters,
        )
        io_bytes, _ = _seam_bytes_and_flops(tokens, args.hidden, 4)
        gbps = io_bytes / (mega_us * 1e-6) / 1e9
        pct_bw = (gbps / S5000_PEAK_BW_GBPS) * 100.0
        speedup = decomp_us / mega_us if mega_us > 0 else 0.0
        print(
            f"{tokens:>7d} {decomp_us:>12.2f} {mega_us:>12.2f} "
            f"{speedup:>8.2f}x {gbps:>10.1f} {pct_bw:>7.1f}% {max_y_diff:>11.3e}"
        )
        torch.musa.empty_cache()


if __name__ == "__main__":
    main()
