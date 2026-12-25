"""Per-step KL breakdown between two Q4L1 dumps."""
import struct, sys
import numpy as np


def load(p):
    b = open(p, "rb").read()
    (v,) = struct.unpack("<I", b[4:8])
    a = np.frombuffer(b[8:], dtype="<f4")
    return a[: (a.size // v) * v].reshape(-1, v).astype(np.float64)


A, B = load(sys.argv[1]), load(sys.argv[2])
n = min(len(A), len(B))
A, B = A[:n], B[:n]
P = np.exp(A - A.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
Q = np.exp(B - B.max(1, keepdims=True)); Q /= Q.sum(1, keepdims=True)
kl = (P * (np.log(P + 1e-30) - np.log(Q + 1e-30))).sum(1)
same = (A.argmax(1) == B.argmax(1))
for i in range(n):
    print(f"step {i:2d} kl={kl[i]:.4f} same_top={bool(same[i])} maxdlogit={np.abs(A[i]-B[i]).max():.3f}")
print("mean", kl.mean(), "median", np.median(kl), "max", kl.max(), "p90", np.percentile(kl, 90))
