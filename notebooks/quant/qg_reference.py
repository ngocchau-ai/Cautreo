#!/usr/bin/env python3
"""QG reference packer (numpy only). Mirrors crates/cautreo-quant/src/pack.rs.

Layout per group of `group` weights: f16 scale s, f16 zero z, then `bits`-bit codes
(LSB-first little endian); value = s*q + z. Fit: start from min/max, then LS_ITERS rounds of
"assign codes against f16-rounded (s,z)" + 2x2 least-squares solve; every candidate is rounded
to f16 and re-assigned; lowest SSE wins (strict <, min/max first). Sums are sequential on
purpose so the float64 results match the Rust implementation.

Usage: python qg_reference.py [out.json]   (default: bench/vectors/quant/qg_ref.json)
"""
import json
import math
import os
import sys

import numpy as np

LS_ITERS = 8


def f16(x):
    return float(np.float16(np.float32(x)))


def assign(g, s, z, qmax):
    if s == 0.0:
        return [0] * len(g)
    return [int(min(max(math.floor((x - z) / s + 0.5), 0), qmax)) for x in g]


def sse(g, s, z, q):
    t = 0.0
    for x, c in zip(g, q):
        e = s * c + z - x
        t += e * e
    return t


def finish(g, s, z, qmax):
    sh, zh = f16(s), f16(z)
    q = assign(g, sh, zh, qmax)
    return sh, zh, sse(g, sh, zh, q), q


def solve_ls(g, q):
    n = float(len(g))
    sq = sqq = sx = sqx = 0.0
    for x, c in zip(g, q):
        c = float(c)
        sq += c
        sqq += c * c
        sx += x
        sqx += c * x
    det = n * sqq - sq * sq
    if abs(det) < 1e-12:
        return None
    s = (n * sqx - sq * sx) / det
    return s, (sx - s * sq) / n


def fit_group(g, bits):
    qmax = (1 << bits) - 1
    lo, hi = min(g), max(g)
    s = (hi - lo) / qmax
    s = s if (math.isfinite(s) and s > 0.0) else 0.0
    z = lo
    best = finish(g, s, z, qmax)
    if s > 0.0:
        for _ in range(LS_ITERS):
            q = assign(g, f16(s), f16(z), qmax)
            r = solve_ls(g, q)
            if r is None or not (r[0] > 0.0 and math.isfinite(r[0]) and math.isfinite(r[1])):
                break
            s, z = r
            cand = finish(g, s, z, qmax)
            if cand[2] < best[2]:
                best = cand
    return best  # (s16, z16, sse, codes)


def pack_matrix(mat, bits, group):
    scales, zeros, codes = [], [], []
    for row in mat:
        for i in range(0, len(row), group):
            g = [float(v) for v in row[i : i + group]]
            s, z, _, q = fit_group(g, bits)
            scales.append(s)
            zeros.append(z)
            codes.extend(q)
    return scales, zeros, codes


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "bench", "vectors", "quant", "qg_ref.json")
    rng = np.random.default_rng(1234)
    rows, cols, group = 4, 64, 32
    mat = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)
    cases = []
    for bits in (2, 3, 4):
        s, z, c = pack_matrix(mat, bits, group)
        cases.append({"bits": bits, "scales": s, "zeros": z, "codes": c})
    doc = {"rows": rows, "cols": cols, "group": group,
           "data": [float(v) for v in mat.reshape(-1)], "cases": cases}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    print("wrote", out)


if __name__ == "__main__":
    main()
