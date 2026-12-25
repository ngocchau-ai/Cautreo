"""Per-layer / per-head magnitude structure of the dumped K rows.

Dump rows cycle layers (10 full-attn layers) per token per push order: row % 10 = layer.
Reports chan RMS CV, max/median channel, and head-mean RMS for raw and rotated.
"""
import json, struct, sys
import numpy as np

p = sys.argv[1]
b = open(p, "rb").read()
(nch,) = struct.unpack("<I", b[:4])
a = np.frombuffer(b[4:], dtype="<f4")
nrow = a.size // (2 * nch)
a = a[: nrow * 2 * nch].reshape(nrow, 2, nch).astype(np.float64)
NL = 10
print("rows", nrow, "per layer", nrow // NL)
for lab, i in (("raw", 0), ("rot", 1)):
    print("==", lab)
    for l in range(NL):
        x = a[l::NL, i, :]
        rms = np.sqrt((x ** 2).mean(0))
        head0 = rms[:256].mean(); head1 = rms[256:].mean()
        q = np.percentile(rms, [1, 50, 99])
        print(f" L{l:2d} cv={rms.std()/rms.mean():.3f} max/med={rms.max()/np.median(rms):.2f} "
              f"p1/p50/p99={q[0]:.4f}/{q[1]:.4f}/{q[2]:.4f} h0={head0:.3f} h1={head1:.3f} "
              f"topch={int(rms.argmax())} top={rms.max():.3f}")
