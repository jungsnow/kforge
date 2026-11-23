"""Shared pieces of the glm53moe harness: case names, inputs, the ctypes view of a kernel library, the clock.

The weights, the routing table and the torch reference come from the campaign's op test (test_moe_decode.py in
cfg["optests"]), so a kforge number is a number of that test: wall time per call of a replayed CUDA graph of 64
calls that cycle through rotated copies of the layer's weights (a call never finds its experts cache resident).
"""
from __future__ import annotations

import ctypes
import re
import statistics
import sys
import time

E, TOPK, DIM, INTER = 289, 9, 4096, 512          # GLM-5.3-Flash at TP4: 288 routed experts + the shared one
EXPERT_BYTES = (2 * INTER * DIM, DIM * INTER)    # e4m3 weights of one expert: gate/up (kernel 1), down (kernel 2)
ROUTING = {"": "random", "s": "skew2", "x": "same"}
GRAPH_CALLS = 64
SEED = 1234


def parse_case(name: str) -> tuple:
    """T16 -> (16, "random"); T16s -> 16 tokens that favour 16 hot experts; T16x -> all tokens pick one expert set."""
    m = re.fullmatch(r"T(\d+)([sx]?)", name)
    if not m or not 1 <= int(m.group(1)) <= 64:
        raise ValueError(f"a case looks like T16, T16s or T16x with 1 to 64 tokens, not {name!r}")
    return int(m.group(1)), ROUTING[m.group(2)]


def optest(path: str):
    """The campaign's op test module; importing it makes cuda the default torch device."""
    sys.path.insert(0, path)
    import test_moe_decode as T
    return T


def make_weights(T):
    import torch
    torch.manual_seed(SEED)
    return T.make_weights("fp8", E, INTER, DIM, torch.bfloat16)


def make_case(T, case: str, x_scale: float = 1.0) -> tuple:
    """(x, topk_weights, topk_ids, distinct experts) of a case; the seed depends on the token count only."""
    import torch
    tok, routing = parse_case(case)
    torch.manual_seed(SEED + tok)
    ids, wts = T.make_routing(tok, E, TOPK, routing)
    x = (torch.randn((tok, DIM), dtype=torch.float32) * x_scale).to(torch.bfloat16)
    return x, wts, ids, int(torch.unique(ids).numel())


def rotation(weights: dict, n: int) -> list:
    """n sets of the layer's weights and block scales; set 0 is the original."""
    import torch
    keys = ("w1", "w2", "w1_scale", "w2_scale")
    out = [{k: weights[k] for k in keys}]
    for _ in range(n - 1):
        out.append({k: weights[k].clone() for k in keys})
    torch.cuda.synchronize()
    return out


class Lib:
    """One built kernel library (kernel.cu), called through ctypes on the current torch stream.

    int fmoe_spike_fwd(x, w1, s1, w2, s2, ids, wts, hbuf, ctrl, out, zero, done, tok, slots, inter, limit, mode,
                       variant, epoch, stream): see CONTRACT.md. The workspace is allocated here, once per library.
    """

    def __init__(self, so: str, variant: int = 3):
        import torch
        self.torch, self.variant, self.calls = torch, int(variant), 0
        self.lib = ctypes.CDLL(so)
        self.lib.fmoe_spike_fwd.restype = ctypes.c_int
        self.lib.fmoe_spike_fwd.argtypes = ([ctypes.c_void_p] * 12 + [ctypes.c_int] * 3
                                            + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_uint,
                                               ctypes.c_void_p])
        # hbuf [576, 512] bf16; ctrl 32 KiB (the work list of the expert-major path); a zero page; done 16 MiB (done
        # flags of the one-launch path, or the fp32 partial results [576, 4096] of the expert-major path)
        self.ws = (torch.zeros((64 * TOPK, INTER), dtype=torch.bfloat16), torch.zeros((8192,), dtype=torch.int32),
                   torch.zeros((4096,), dtype=torch.uint8), torch.zeros((4 * 1024 * 1024,), dtype=torch.int32))

    def fwd(self, x, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, swiglu_limit: float = 0.0, mode: int = 0):
        torch = self.torch
        tok, slots = topk_ids.shape
        out = torch.empty((tok, DIM), dtype=torch.bfloat16)
        hbuf, ctrl, zero, done = self.ws
        self.calls += 1          # the epoch argument: consecutive launches get different values
        rc = self.lib.fmoe_spike_fwd(
            x.data_ptr(), w1.data_ptr(), w1_scale.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(),
            topk_ids.data_ptr(), topk_weights.data_ptr(), hbuf.data_ptr(), ctrl.data_ptr(), out.data_ptr(),
            zero.data_ptr(), done.data_ptr(), tok, slots, w2.shape[2], float(swiglu_limit), int(mode), self.variant,
            self.calls & 0xFFFFFFFF, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"fmoe_spike_fwd returned {rc} (tok {tok}, slots {slots}, inter {w2.shape[2]})")
        return out


class Floor:
    """The op's fixed pure-read kernel (binding.cu): the time a launch needs to read n cold bytes and do nothing."""

    def __init__(self, so: str):
        import torch
        self.torch = torch
        self.lib = ctypes.CDLL(so)
        self.lib.fmoe_floor_read.restype = ctypes.c_int
        self.lib.fmoe_floor_read.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int, ctypes.c_void_p,
                                             ctypes.c_void_p]
        self.sink = torch.zeros((4096,), dtype=torch.int32)

    def read(self, buf, nbytes: int, gx: int = 256):
        assert nbytes <= buf.numel() * buf.element_size(), "floor read past the end of the buffer"
        rc = self.lib.fmoe_floor_read(buf.data_ptr(), int(nbytes), int(gx), self.sink.data_ptr(),
                                      self.torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"fmoe_floor_read returned {rc}")
        return self.sink


def make_graph(call, n_rot: int, calls: int = GRAPH_CALLS):
    """A CUDA graph of `calls` calls; call(i) launches the op on rotation i."""
    import torch
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(calls):
            call(i % n_rot)
    return graph


def replay_stats(call, n_rot: int, replays: int = 60, profile: bool = True) -> tuple:
    """(median us, min us, [(kernel name, launches per call, device us per call)]) of a replayed graph of
    GRAPH_CALLS calls. The kernel rows come from a profiled replay, so they include the profiler's cost per launch."""
    import torch
    import torch.profiler as tpf
    graph = make_graph(call, n_rot)
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    walls = []
    for _ in range(replays):
        t0 = time.perf_counter()
        graph.replay()
        torch.cuda.synchronize()
        walls.append(time.perf_counter() - t0)
    rows = []
    if profile:
        # The ROCm profiler can miss the first launches of a short window: profile a few replays and normalize by
        # the least frequent kernel (one launch per call).
        with tpf.profile(activities=[tpf.ProfilerActivity.CPU, tpf.ProfilerActivity.CUDA]) as prof:
            for _ in range(4):
                graph.replay()
            torch.cuda.synchronize()
        kernels = {}
        for ev in prof.events():
            if "CUDA" not in str(ev.device_type):
                continue
            cnt, us = kernels.get(ev.name, (0, 0.0))
            kernels[ev.name] = (cnt + 1, us + ev.self_device_time_total)
        seen = min((c for c, _ in kernels.values()), default=1)
        rows = sorted(([n, round(c / seen), t / c * round(c / seen)] for n, (c, t) in kernels.items()),
                      key=lambda r: -r[2])
    del graph
    return statistics.median(walls) / GRAPH_CALLS * 1e6, min(walls) / GRAPH_CALLS * 1e6, rows
