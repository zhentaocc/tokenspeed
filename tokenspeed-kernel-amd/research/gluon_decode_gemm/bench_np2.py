# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""np2-tile Gluon GEMM (mm_np2.py) vs tuned hipBLASLt and the 8-wave Stream-K
kernel (mm_streamk8w.py), same process.

C = A @ W.T, cold rotating weights, HIP-graph replay, median us/call; every
round times every method once, in the same order. Each config is checked
against an FP32 torch reference first.

usage: bench_np2.py --shapes gate_up --rows 256 [--cfgs JSON | --sweep]
       [--tuned-file CSV] [--sk8w] [--rounds 3] [--out res.jsonl]
A config is (BM, BN0, BN1, BK, WM, WN, NS[, XCDS, SPLIT_K, PREFETCH]).
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics

import torch
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import mm_np2 as NP2

SHAPES = {
    "qkv": (14336, 5120),
    "o": (5120, 6144),
    "gdn_in": (16480, 5120),
    "gate_up": (34816, 5120),
    "down": (5120, 17408),
}

# Best 8-wave Stream-K config per (shape, M) of the i95-gluon sweep.
SK8W_BEST = {
    ("down", 64): [64, 64, 4, 2, 256, 8, 1, 4],
    ("down", 128): [64, 64, 4, 2, 256, 8, 1, 4],
    ("down", 256): [128, 64, 2, 4, 256, 8, 1, 3],
    ("down", 512): [128, 128, 4, 2, 256, 8, 1, 2],
    ("gate_up", 64): [64, 64, 4, 2, 256, 8, 1, 0],
    ("gate_up", 128): [64, 64, 4, 2, 256, 8, 1, 0],
    ("gate_up", 256): [128, 64, 2, 4, 256, 8, 1, 0],
    ("gate_up", 512): [128, 128, 4, 2, 256, 8, 1, 2],
    ("gdn_in", 64): [64, 64, 2, 4, 256, 8, 0, 0],
    ("gdn_in", 128): [64, 64, 2, 4, 256, 8, 1, 0],
    ("gdn_in", 256): [128, 64, 4, 2, 256, 8, 0, 0],
    ("gdn_in", 512): [128, 64, 4, 2, 256, 8, 2, 0],
    ("o", 64): [64, 64, 2, 4, 256, 8, 1, 0],
    ("o", 128): [64, 64, 2, 4, 256, 8, 1, 0],
    ("o", 256): [64, 64, 2, 4, 256, 8, 1, 0],
    ("o", 512): [64, 64, 2, 4, 256, 8, 0, 0],
    ("qkv", 64): [64, 64, 2, 4, 256, 8, 1, 0],
    ("qkv", 128): [64, 64, 2, 4, 256, 8, 1, 4],
    ("qkv", 256): [64, 64, 4, 2, 256, 8, 0, 0],
    ("qkv", 512): [128, 64, 4, 2, 256, 8, 0, 0],
}

# (BN0, BN1) splits of the weight tile widths tried.
WIDTHS = {
    64: (64, 0),
    80: (64, 16),
    96: (64, 32),
    128: (128, 0),
    144: (128, 16),
    160: (128, 32),
    192: (128, 64),
    256: (256, 0),
}


def sweep(M, N, K, cus=256, loose=False):
    """Configs whose tile count fills the CUs in about one or two rounds.

    Per tile shape and prefetch mode: the deepest LDS ring that fits. Split-K
    only when the data-parallel tiles cannot fill the CUs.
    """
    out = []
    for bm, bn, bk, (wm, wn), sk, pf in itertools.product(
        (32, 64, 128, 256),
        WIDTHS,
        (32, 64, 128),
        ((4, 1), (2, 2), (8, 1), (4, 2)),
        (1, 2, 4),
        (0, 1),
    ):
        if (wm, wn) == (4, 2) and not loose:
            continue
        if bm > max(32, M) or (wm == 8 and bm < 128):
            continue
        n0, n1 = WIDTHS[bn]
        fits = [
            NP2.Np2Config(bm, n0, n1, bk, wm, wn, ns, 8, sk, pf)
            for ns in (6, 5, 4, 3, 2)
            if NP2.config_fits(
                NP2.Np2Config(bm, n0, n1, bk, wm, wn, ns, 8, sk, pf), M, N, K
            )
        ]
        if not fits:
            continue
        dp = NP2.num_tiles(fits[0], M, N)
        if sk > 1 and dp * sk / 2 >= 0.85 * cus:
            continue
        rounds = dp * sk / cus
        frac = rounds - int(rounds)
        lo, gap = (0.5, 0.5) if loose else (0.8, 0.8)
        if rounds < lo or rounds > 2.05 or (rounds > 1.05 and 0 < frac < gap):
            continue
        out += fits[:2] if loose else fits[:1]
    return out


def time_graph(fn, ws, reps):
    for w in ws[:2]:
        fn(w)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            for w in ws:
                fn(w)
    torch.cuda.synchronize()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3 / len(ws))
    del g
    return statistics.median(ts)


def relerr(out, ref):
    return ((out.float() - ref).abs().max() / ref.abs().max()).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", default="gate_up")
    p.add_argument("--rows", default="256")
    p.add_argument("--cfgs", default=None)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--loose", action="store_true", help="wider sweep")
    p.add_argument("--tuned-file", default=None)
    p.add_argument("--no-torch", action="store_true")
    p.add_argument("--sk8w", action="store_true")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--cold-bytes", type=float, default=2.2e9)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    if a.tuned_file:
        from tokenspeed_kernel.ops.gemm._hipblaslt.tuning import (
            load_hipblaslt_tuned_solutions,
        )

        assert load_hipblaslt_tuned_solutions(a.tuned_file), "tuned file not loaded"
    if a.sk8w:
        from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import mm_streamk8w as SK8
    torch.manual_seed(0)
    fo = open(a.out, "a") if a.out else None

    def emit(rec):
        print(json.dumps(rec), flush=True)
        if fo:
            fo.write(json.dumps(rec) + "\n")
            fo.flush()

    for name in a.shapes.split(","):
        n, k = SHAPES[name] if name in SHAPES else map(int, name.split("x"))
        nw = max(4, -(-int(a.cold_bytes) // (n * k * 2)))
        ws = [
            torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
            for _ in range(nw)
        ]
        for m in map(int, a.rows.split(",")):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
            part = torch.empty(m, n, device="cuda", dtype=torch.float32)
            refs = [x.float() @ ws[i].float().t() for i in (0, 1)]
            if a.cfgs:
                cfgs = [NP2.Np2Config(*c) for c in json.loads(a.cfgs)]
            elif a.sweep:
                cfgs = sweep(m, n, k, loose=a.loose)
            else:
                cfgs = []
            methods = []
            if not a.no_torch:
                methods.append(
                    ("tuned" if a.tuned_file else "torch", None,
                     lambda w: torch.mm(x, w.t(), out=out))
                )  # fmt: skip
            if a.sk8w:
                c8 = tuple(SK8W_BEST[(name, m)])
                methods.append(
                    ("sk8w", list(c8),
                     lambda w, c8=c8: SK8.launch_gluon_mm_a16w16_streamk8w_gfx950(x, w, out, c8))
                )  # fmt: skip
            for c in cfgs:
                if not NP2.config_fits(c, m, n, k):
                    print(f"  skip {tuple(c)}", flush=True)
                    continue

                def fn(w, c=c):
                    return NP2.launch_gluon_mm_a16w16_np2_gfx950(
                        x, w, out, c, partials=part
                    )

                methods.append(("np2", list(c), fn))
            ok = []
            for meth, c, fn in methods:
                try:
                    err = 0.0
                    for i in (0, 1):
                        out.zero_()
                        fn(ws[i])
                        torch.cuda.synchronize()
                        err = max(err, relerr(out, refs[i]))
                except Exception as e:  # noqa: BLE001
                    print(f"  FAIL {meth} {c}: {str(e)[:400]}", flush=True)
                    continue
                if not err < 1e-2:
                    print(f"  BAD {meth} {c} err {err:.2e}", flush=True)
                    continue
                ok.append((meth, c, fn, err))
            for r in range(a.rounds):
                for meth, c, fn, err in ok:
                    us = time_graph(fn, ws, a.reps)
                    emit(
                        dict(shape=name, m=m, method=meth, cfg=c, us=round(us, 2),
                             relerr=float(f"{err:.2e}"), round=r)
                    )  # fmt: skip
        del ws
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
