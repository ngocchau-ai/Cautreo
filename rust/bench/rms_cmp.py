"""RMS/mean/correlation comparison: z3-decoded PLE rows vs the GGUF IQ4_NL rows.

The z3 table is compressed from the BF16 original, NOT from the IQ4_NL copy in the UD-IQ1_S
GGUF, so per-element differences are expected; the rows should have matching scale, shape, and
very high cosine similarity if both encode the same table.

Usage: python3 rms_cmp.py <rows.txt> <z3.f32> <gguf_part2>  (rows sorted ascending, matching
the dump order: z3_dump <table> r0 n out where the rows are the same sorted IDs)
"""
import struct, sys
import numpy as np

KP = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def dequant_iq4nl(row_bytes):
    """row: 72 bytes for 128 values (4 blocks: f16 d + 16 nibble bytes)."""
    out = np.empty(128, dtype=np.float32)
    for b in range(4):
        blk = np.frombuffer(row_bytes[b * 18:(b + 1) * 18], dtype=np.uint8)
        d = np.frombuffer(bytes(row_bytes[b * 18:b * 18 + 2]), dtype='<f2')[0].astype(np.float32)
        lo = blk[2:18] & 0x0f
        hi = blk[2:18] >> 4
        out[b * 32:b * 32 + 16] = d * KP[lo]
        out[b * 32 + 16:b * 32 + 32] = d * KP[hi]
    return out


def main():
    rows = [int(x) for x in open(sys.argv[1]).read().split()]
    z = np.fromfile(sys.argv[2], dtype='<f4').reshape(-1, 128)
    assert len(z) == len(rows), (len(z), len(rows))
    g = open(sys.argv[3], 'rb')
    DS = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    RB = 72
    gv = np.empty((len(rows), 128), dtype=np.float32)
    for i, r in enumerate(rows):
        g.seek(DS + r * RB)
        gv[i] = dequant_iq4nl(g.read(RB))
    rms_z = np.sqrt((z * z).mean(axis=1))
    rms_g = np.sqrt((gv * gv).mean(axis=1))
    zc = z - z.mean(axis=1, keepdims=True)
    gc = gv - gv.mean(axis=1, keepdims=True)
    cos = (zc * gc).sum(axis=1) / np.sqrt((zc * zc).sum(axis=1) * (gc * gc).sum(axis=1))
    rel = np.sqrt(((z - gv) ** 2).sum(axis=1) / (gv * gv).sum(axis=1))
    print(f"rows={len(rows)}")
    print(f"rms_z3   mean={rms_z.mean():.5f} min={rms_z.min():.5f} max={rms_z.max():.5f}")
    print(f"rms_iq4nl mean={rms_g.mean():.5f} min={rms_g.min():.5f} max={rms_g.max():.5f}")
    print(f"rms ratio z3/iq4nl mean={np.mean(rms_z / rms_g):.4f} min={np.min(rms_z / rms_g):.4f} max={np.max(rms_z / rms_g):.4f}")
    print(f"mean_z3={z.mean():.6f} mean_iq4nl={gv.mean():.6f}")
    print(f"cosine per-row mean={cos.mean():.4f} min={cos.min():.4f} p10={np.percentile(cos, 10):.4f}")
    print(f"rel L2 err per-row mean={rel.mean():.4f} median={np.median(rel):.4f}")
    print(f"finite={bool(np.isfinite(z).all())} nonzero_rows={int((rms_z > 0).sum())}")


if __name__ == '__main__':
    main()
