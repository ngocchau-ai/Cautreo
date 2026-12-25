"""KL / same-top / greedy-match between two Q4L1 logit dumps."""
import struct, sys
import numpy as np


def load(p):
    b = open(p, "rb").read()
    assert b[:4] == b"Q4L1", p
    (v,) = struct.unpack("<I", b[4:8])
    rest = np.frombuffer(b[8:], dtype="<f4")
    n = rest.size // v
    return rest[: n * v].reshape(n, v).astype(np.float64)


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def main(a, b):
    A, B = load(a), load(b)
    n = min(len(A), len(B))
    A, B = A[:n], B[:n]
    P, Q = softmax(A), softmax(B)
    kl = float(((P * (np.log(P + 1e-30) - np.log(Q + 1e-30))).sum(axis=1)).mean())
    topA, topB = A.argmax(1), B.argmax(1)
    same = float((topA == topB).mean() * 100)
    # top-5 overlap
    t5a = np.argsort(-A, axis=1)[:, :5]
    t5b = np.argsort(-B, axis=1)[:, :5]
    ov = float(np.mean([len(set(x) & set(y)) / 5 for x, y in zip(t5a, t5b)]) * 100)
    print(f"steps={n} kl={kl:.5f} same_top={same:.1f}% top5_overlap={ov:.1f}% greedy_match={'yes' if (topA==topB).all() else 'no'}")
    return dict(steps=n, kl=kl, same_top_pct=same, top5_overlap_pct=ov, greedy_match=(topA == topB).all())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
