"""Read scalar metadata from a GGUF header (no external deps)."""
import struct, sys

GGUF = "D:/vivy_test/models/qwen4_iq1s/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
WANT = ("attention.head_count", "attention.head_count_kv", "attention.key_length",
        "block_count", "nextn_predict_layers", "embedding_length", "rope.freq_base")

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)


def rstr(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def rval(f, t):
    if t == T_U8:
        return struct.unpack("<B", f.read(1))[0]
    if t == T_I8:
        return struct.unpack("<b", f.read(1))[0]
    if t == T_U16:
        return struct.unpack("<H", f.read(2))[0]
    if t == T_I16:
        return struct.unpack("<h", f.read(2))[0]
    if t == T_U32:
        return struct.unpack("<I", f.read(4))[0]
    if t == T_I32:
        return struct.unpack("<i", f.read(4))[0]
    if t == T_F32:
        return struct.unpack("<f", f.read(4))[0]
    if t == T_BOOL:
        return struct.unpack("<B", f.read(1))[0]
    if t == T_STR:
        return rstr(f)
    if t == T_U64:
        return struct.unpack("<Q", f.read(8))[0]
    if t == T_I64:
        return struct.unpack("<q", f.read(8))[0]
    if t == T_F64:
        return struct.unpack("<d", f.read(8))[0]
    if t == T_ARR:
        et, n = struct.unpack("<IQ", f.read(12))
        return [rval(f, et) for _ in range(n)]
    raise ValueError(t)


def main():
    with open(GGUF, "rb") as f:
        magic = f.read(4)
        (ver,) = struct.unpack("<I", f.read(4))
        (n_tensors,) = struct.unpack("<Q", f.read(8))
        (n_kv,) = struct.unpack("<Q", f.read(8))
        print("magic", magic, "ver", ver, "tensors", n_tensors, "kv", n_kv)
        for _ in range(n_kv):
            k = rstr(f)
            (t,) = struct.unpack("<I", f.read(4))
            v = rval(f, t)
            if any(k.endswith(w) for w in WANT):
                print(k, "=", v)


main()
