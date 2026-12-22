"""Experimental request-local full text-decoder CUDA graphs (FA2 2.8.3).
No screening policy, decoding/stopping rules, or model weights are changed.
Only the single-request, unpadded, text-only greedy screening benchmark is supported.
"""
import argparse
import gc
import hashlib
import os
import statistics
import time
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch
from transformers import modeling_flash_attention_utils as flash_utils

from mage_flow.pipeline import MageFlowPipeline
from mage_flow.models.modules._attn_backend import set_attn_backend


def signature(verdict):
    return verdict.violates, tuple(verdict.categories), verdict.reason, verdict.raw


def checked(verdict):
    if verdict.reason.startswith("filter error") or not verdict.raw:
        raise RuntimeError("Screening did not return a normal verdict: " + verdict.reason)
    return signature(verdict)


def benchmark_warm(pipe, args):
    """Independent-process, warm-allocator measurement of normal inference."""
    optimized = args.warm_allocator == "optimized"
    for flag in ("MAGE_FLOW_OPT_A", "MAGE_FLOW_OPT_B", "MAGE_FLOW_OPT_SCREENING"):
        os.environ[flag] = str(int(optimized))
    measurements = []
    digests = set()
    for i in range(args.warmup + args.repeats):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        images = pipe.generate([args.prompt], heights=[args.size], widths=[args.size],
                               seeds=[42], steps=4, cfg=1, batch_cfg=True)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        metrics = (elapsed, torch.cuda.max_memory_allocated()/2**20,
                   torch.cuda.max_memory_reserved()/2**20)
        if optimized:
            stats = getattr(pipe.model.txt_enc, "_last_screening_graph_stats", None)
            assert stats is not None and stats[1] > 0, "No decoder graph replays"
        digest = hashlib.sha256(images[0].tobytes()).hexdigest()
        digests.add(digest)
        print("warm allocator", args.warm_allocator, "iteration", i,
              "ms/allocated/reserved", metrics, flush=True)
        if i >= args.warmup:
            measurements.append(metrics)
    assert len(digests) == 1, "Image changed between repeated requests"
    print("FINAL", args.warm_allocator, "ms/allocated/reserved:",
          [statistics.median(col) for col in zip(*measurements)], flush=True)
    print("IMAGE SHA256:", next(iter(digests)), flush=True)
    print("RESIDENT MiB:", torch.cuda.memory_allocated()/2**20, flush=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mage-flow-community/Mage-Flow-Turbo")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--original-baseline", action="store_true",
                   help="Compare original FA2 execution against all four inference optimizations")
    p.add_argument("--order", choices=("alternating", "baseline-first", "candidate-first"),
                   default="alternating", help="Control validation, warmup and timed pair order")
    p.add_argument("--default-stream", action="store_true",
                   help="Exercise the normal default-stream production entry point")
    p.add_argument("--warm-allocator", choices=("original", "optimized"),
                   help="Measure normal pipeline requests in a fresh process, without cache flushing")
    p.add_argument("--prompt", default="A mountain lake reflecting a clear blue sky")
    args = p.parse_args()
    assert args.warmup >= 0 and args.repeats >= 1
    import flash_attn
    import transformers
    assert flash_attn.__version__ == "2.8.3" and transformers.__version__ == "5.5.0"
    assert torch.cuda.get_device_capability()[0] == 8
    set_attn_backend("flash2")
    pipe = MageFlowPipeline.from_pretrained(args.model, device="cuda", attn_type="flash2")
    if args.warm_allocator:
        benchmark_warm(pipe, args)
        return
    enc = pipe.model.txt_enc
    hf = enc.hf_module
    text = hf.model.language_model
    assert text.config._attn_implementation == "flash_attention_2"
    assert len(text.layers) == 36
    print("GPU:", torch.cuda.get_device_name(), "FA2:", flash_attn.__version__,
          "baseline:", "original FA2" if args.original_baseline else "layout reuse + fused modulation + FA2 sync",
          "candidate: layout reuse + fused modulation + request-local FA2 decoder graphs", flush=True)
    original_screen, original_generate = enc.screen_text, hf.generate
    original_check = flash_utils._is_packed_sequence
    # Reuse rather than create CUDA streams per graph/request.
    benchmark_stream = torch.cuda.default_stream() if args.default_stream else torch.cuda.Stream()
    torch.cuda.synchronize()

    def packed_check(position_ids, batch_size):
        if (isinstance(position_ids, torch.Tensor) and position_ids.shape == (1, 1)
                and position_ids.dtype == torch.int64 and batch_size == 1):
            return False
        return original_check(position_ids, batch_size)

    def run(candidate, validate=False):
        with torch.cuda.stream(benchmark_stream):
            return run_on_stream(candidate, validate)

    def run_on_stream(candidate, validate=False):
        optimized = candidate or not args.original_baseline
        os.environ["MAGE_FLOW_OPT_A"] = os.environ["MAGE_FLOW_OPT_B"] = str(int(optimized))
        os.environ["MAGE_FLOW_OPT_SCREENING"] = str(int(candidate))
        logits, tokens, verdicts, dit, stats, screen_ms = [], [], [], [], [], []
        screen_end = []
        def screened(prompt, *a, **kw):
            before = torch.cuda.memory_allocated()
            t_screen = time.perf_counter()
            def generate(*ga, **gkw):
                out = original_generate(*ga, **gkw)
                if validate:
                    tokens.append(out.detach().cpu().clone())
                return out
            def record_logits(_mod, _inp, out):
                logits.append(out.logits.detach().cpu().clone())
            try:
                with ExitStack() as stack:
                    if optimized and not candidate:
                        stack.enter_context(patch.object(flash_utils, "_is_packed_sequence", packed_check))
                    stack.enter_context(patch.object(hf, "generate", generate))
                    if validate:
                        hook = hf.register_forward_hook(record_logits)
                        stack.callback(hook.remove)
                    verdict = original_screen(prompt, *a, **kw)
                verdicts.append(checked(verdict))
                return verdict
            finally:
                if candidate:
                    graph_stats = getattr(enc, "_last_screening_graph_stats", None)
                    assert graph_stats is not None, "Production screening graph path was not selected"
                    stats.append(graph_stats)
                # Time the actual post-screen generation interval separately.
                # All mandatory policy checks still run on every request.
                torch.cuda.synchronize()
                boundary = time.perf_counter()
                screen_ms.append((boundary-t_screen)*1000)
                screen_end.append(boundary)
                if validate:
                    print("post-screen allocated delta MiB:",
                          (torch.cuda.memory_allocated()-before)/2**20, flush=True)

        # All graph captures
        # happen inside the timed request and are discarded before DiT.
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        resident_before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        def record_dit(_mod, _inp, out):
            dit.append(out.detach().cpu().clone())
        start = time.perf_counter()
        with ExitStack() as stack:
            stack.enter_context(patch.object(enc, "screen_text", screened))
            if validate:
                hook = pipe.model.transformer.register_forward_hook(record_dit)
                stack.callback(hook.remove)
            images = pipe.generate([args.prompt], heights=[args.size], widths=[args.size],
                                   seeds=[42], steps=4, cfg=1, batch_cfg=True)
        torch.cuda.synchronize()
        end = time.perf_counter()
        ms = (end-start)*1000
        assert len(verdicts) == len(screen_end) == 1
        assert not verdicts[0][0], "Benchmark prompt must pass the original content policy"
        generation_ms = (end-screen_end[0])*1000
        if candidate:
            assert stats and stats[0][1] > 0, "No decoder graph replays"
        resident_after = torch.cuda.memory_allocated()
        peak = torch.cuda.max_memory_allocated()
        metrics = (ms, peak/2**20, torch.cuda.max_memory_reserved()/2**20,
                   (peak-resident_before)/2**20, (resident_after-resident_before)/2**20,
                   screen_ms[0], generation_ms)
        print("graph", candidate, "validation", validate,
              "ms/allocated/reserved/peak_delta/resident_delta/screen_ms/generation_ms", metrics,
              "screen_ms", screen_ms, "generation_ms", generation_ms,
              "captures/replays/setup_ms", stats, flush=True)
        return metrics, (logits, tokens, verdicts, dit, [np.asarray(im).copy() for im in images])

    first_pair = (True, False) if args.order == "candidate-first" else (False, True)
    print("order:", args.order, "prompt:", repr(args.prompt), flush=True)
    validation = {}
    for candidate in first_pair:
        _, validation[candidate] = run(candidate, True)
    a, b = validation.pop(False), validation.pop(True)
    for name, aa, bb in zip(("logits", "tokens", "verdict", "DiT", "image"), a, b):
        assert len(aa) == len(bb) and len(aa) > 0, name
        equal = all(torch.equal(x,y) if isinstance(x, torch.Tensor)
                    else np.array_equal(x,y) if isinstance(x, np.ndarray)
                    else x == y for x,y in zip(aa,bb))
        print(name, "exact:", equal, "count:", len(aa), flush=True)
        assert equal, name + " mismatch; reject candidate"
    del a, b
    for _ in range(args.warmup):
        for candidate in first_pair:
            run(candidate)
    torch.cuda.synchronize()
    steady_resident = torch.cuda.memory_allocated()
    results = {False: [], True: []}
    by_order = {"baseline-first": [], "candidate-first": []}
    for i in range(args.repeats):
        pair = first_pair if args.order != "alternating" or i % 2 == 0 else first_pair[::-1]
        pair_ms = {}
        for candidate in pair:
            m, _ = run(candidate)
            results[candidate].append(m)
            pair_ms[candidate] = m[0]
        label = "candidate-first" if pair[0] else "baseline-first"
        by_order[label].append((pair_ms[False], pair_ms[True]))
    for label, pairs in by_order.items():
        if pairs:
            base, opt = map(statistics.median, zip(*pairs))
            print("timed pair order:", label, "pairs:", len(pairs),
                  "baseline_ms:", base, "optimized_ms:", opt,
                  "median paired speedup:", statistics.median(a/b for a,b in pairs),
                  "latency reduction %:", 100*(1-opt/base), flush=True)
    med = {k: [statistics.median(col) for col in zip(*v)] for k,v in results.items()}
    resident_drift = (torch.cuda.memory_allocated()-steady_resident)/2**20
    print("steady-state resident drift MiB:", resident_drift, flush=True)
    print("median ms/allocated/reserved/peak_delta/resident_delta/screen_ms/generation_ms:", med, flush=True)
    for label, col in (("Full request (screening included)", 0),
                       ("Mandatory screening", 5),
                       ("Post-screen generation", 6)):
        base, opt = med[False][col], med[True][col]
        print(f"{label}: baseline={base:.3f} ms optimized={opt:.3f} ms "
              f"reduction={100*(1-opt/base):.2f}% speedup={base/opt:.4f}x", flush=True)
    print("speedup:", med[False][0]/med[True][0],
          "allocated delta MiB:", med[True][1]-med[False][1],
          "reserved delta MiB:", med[True][2]-med[False][2], flush=True)
    assert resident_drift <= 1.0, "Persistent GPU allocations grew after warmup; investigate before accepting"


if __name__ == "__main__":
    main()
