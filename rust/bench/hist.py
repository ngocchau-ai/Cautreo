"""Outlier histogram of K channels: raw vs rotated (CAUTREO_KV1_DUMP file).

File layout: u32 nch, then repeated rows of 2*nch f32: [raw row][rotated row].
For each channel c we compute p99(|x|) / p50(|x|) over the dumped positions, then report the
distribution of that ratio across the 512 channels (and the same for the rotated row).
Usage: python3 hist.py <dumpfile>
"""
import json, struct, sys
import numpy as np

p = sys.argv[1]
b = open(p, "rb").read()
(nch,) = struct.unpack("<I", b[:4])
a = np.frombuffer(b[4:], dtype="<f4")
nrow = a.size // (2 * nch)
a = a[: nrow * 2 * nch].reshape(nrow, 2, nch).astype(np.float64)
raw, rot = a[:, 0, :], a[:, 1, :]


def stats(x, label):
    ab = np.abs(x)
    p50 = np.median(ab, axis=0)
    p99 = np.percentile(ab, 99, axis=0)
    r = p99 / np.maximum(p50, 1e-12)
    # energy concentration: how much of the row L2 sits in the top-10 channels (median over rows)
    e = (x ** 2).sum(axis=1)
    s = np.sort(x ** 2, axis=1)[:, ::-1]
    conc = (s[:, :10].sum(axis=1) / np.maximum(e, 1e-30))
    print(json.dumps(dict(
        label=label, rows=int(x.shape[0]), nch=nch,
        ratio_p99_p50_median=float(np.median(r)), ratio_p99_p50_p90=float(np.percentile(r, 90)),
        ratio_p99_p50_max=float(r.max()),
        ch_max_over_row_rms=float(np.median(np.max(ab, axis=1) / np.sqrt(e / nch))),
        top10_energy_frac=float(np.median(conc)),
        kurtosis=float(np.mean((x / np.maximum(np.abs(x).mean(axis=0), 1e-12)) ** 4) / 1.0),
    )))


stats(raw, "raw")
stats(rot, "rotated")
print("rows", nrow, "channels", nch)
