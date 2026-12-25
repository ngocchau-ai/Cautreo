"""Final evidence for the report: per-channel p99/p50 histogram, score error per group size,
and the per-row energy concentration (per-position outliers)."""
import json, struct, sys
import numpy as np

p = sys.argv[1]
b = open(p, "rb").read()
(nch,) = struct.unpack("<I", b[:4])
a = np.frombuffer(b[4:], dtype="<f4")
nrow = a.size // (2 * nch)
a = a[: nrow * 2 * nch].reshape(nrow, 2, nch).astype(np.float64)
raw, rot = a[:, 0, :], a[:, 1, :]
rng = np.random.default_rng(11)
q = rng.standard_normal(nch)
q /= np.linalg.norm(q)

out = {}
for label, x in (("raw", raw), ("rotated", rot)):
    ab = np.abs(x)
    p50 = np.median(ab, 0); p99 = np.percentile(ab, 99, 0)
    r = p99 / np.maximum(p50, 1e-12)
    hist, edges = np.histogram(r, bins=[0, 2, 3, 4, 5, 6, 8, 1e9])
    # per-row: fraction of row energy in its top 8 channels (per-position outliers)
    s = np.sort(x ** 2, 1)[:, ::-1]
    top8 = (s[:, :8].sum(1) / (x ** 2).sum(1)).mean()
    d = {"p99_p50_hist": hist.tolist(), "p99_p50_edges": [float(e) for e in edges],
         "p99_p50_median": float(np.median(r)), "p99_p50_p90": float(np.percentile(r, 90)),
         "p99_p50_max": float(r.max()), "top8_energy_frac": float(top8)}
    # score error per group size: q.x vs q.xq (relative, per row)
    sc = {}
    for g in (2, 4, 8, 16, 32, 128):
        xg = x.reshape(nrow, -1, g)
        sc_g = np.abs(xg).mean(2, keepdims=True)
        xq = (np.sign(xg) * sc_g).reshape(nrow, nch)
        e = (x - xq) @ q
        base = x @ q
        sc[f"g{g}"] = {"rel_score_err_rms": float(np.sqrt((e ** 2).mean()) / np.sqrt((base ** 2).mean())),
                       "rel_l2": float(np.sqrt(((x - xq) ** 2).sum(1) / (x ** 2).sum(1)).mean())}
    d["score_err"] = sc
    out[label] = d
print(json.dumps(out, indent=1))
