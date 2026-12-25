"""Compare 1-bit encoding schemes on dumped K rows: within-row group scale (current) vs
per-channel fixed scale (whitening, 512 f16/layer) vs rotated variants.

Relative row error = ||x - xq|| / ||x||, and score-facing error: for a random unit probe q,
|q.(x-xq)| / |q.x|.
"""
import json, struct, sys
import numpy as np

p = sys.argv[1]
b = open(p, "rb").read()
(nch,) = struct.unpack("<I", b[:4])
a = np.frombuffer(b[4:], dtype="<f4")
nrow = a.size // (2 * nch)
a = a[: nrow * 2 * nch].reshape(nrow, 2, nch).astype(np.float64)
rng = np.random.default_rng(7)


def relerr(x, xq):
    return float(np.sqrt(((x - xq) ** 2).sum(1) / (x ** 2).sum(1)).mean())


out = {}
for i, label in enumerate(["raw", "rotated"]):
    x = a[:, i, :]
    res = {}
    for g in (2, 4, 8, 16, 32, 128):
        xg = x.reshape(nrow, -1, g)
        d = np.abs(xg).mean(2, keepdims=True)
        res[f"group{g}"] = relerr(x, (np.sign(xg) * d).reshape(nrow, nch))
    # per-channel fixed scale across rows (1 scale per channel, stored once per layer)
    ac = np.abs(x).mean(0, keepdims=True)
    res["perchan_fixed"] = relerr(x, np.sign(x) * ac)
    # per-channel fixed scale with per-row group residual? not 1-bit
    # best-possible per-channel scale (least squares fit of |x| mean -> same as above)
    # global single scale for the whole row
    res["global_row"] = relerr(x, np.sign(x) * np.abs(x).mean(1, keepdims=True))
    # scale per group fitted on 2 bits? (skip)
    out[label] = res
print(json.dumps(out, indent=1))
