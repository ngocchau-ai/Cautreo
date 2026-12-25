"""Quantisation error of the 1-bit plane per scale-group size, raw vs rotated K rows.

From a CAUTREO_KV1_DUMP file (u32 nch, then rows of [raw nch][rotated nch] f32) compute, for each
group size g, the simulated 1-bit encoding (sign + mean|x| scale per group, as Kv1::push does):
  - relative L2 error ||x - xq|| / ||x|| per row (mean over rows)
  - per-channel RMS spread (CV of channel RMS across channels): outlier-ness of K
  - the fraction of rows where max|x|/mean|x| inside a group exceeds 2 (a single bad scale)
"""
import json, struct, sys
import numpy as np

p = sys.argv[1]
b = open(p, "rb").read()
(nch,) = struct.unpack("<I", b[:4])
a = np.frombuffer(b[4:], dtype="<f4")
nrow = a.size // (2 * nch)
a = a[: nrow * 2 * nch].reshape(nrow, 2, nch).astype(np.float64)


def qerr(x, g):
    n = x.shape[1]
    xg = x.reshape(x.shape[0], n // g, g)
    d = np.abs(xg).mean(axis=2, keepdims=True)
    xq = np.sign(xg) * d
    e = np.sqrt(((xg - xq) ** 2).sum(axis=(1, 2)) / np.maximum((x ** 2).sum(axis=1), 1e-30))
    return float(e.mean())


res = {"rows": int(nrow), "nch": nch, "groups": {}}
for i, label in enumerate(["raw", "rotated"]):
    x = a[:, i, :]
    rms = np.sqrt((x ** 2).mean(axis=0))
    res[label] = {
        "chan_rms_cv": float(rms.std() / rms.mean()),
        "chan_rms_max_over_med": float(rms.max() / np.median(rms)),
        "chan_absmean_cv": float(np.abs(x).mean(axis=0).std() / np.abs(x).mean(axis=0).mean()),
    }
    for g in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        res["groups"].setdefault(g, {})[label] = qerr(x, g)
print(json.dumps(res, indent=1))
