"""Hashes of the C++ results for the synthetic samples of tests/ (see README.md).
python3 mau.py <doi_chieu binary> <dir written by write_samples>"""
import os, subprocess, sys, tempfile

ref, d = sys.argv[1:]
out = os.path.join(tempfile.mkdtemp(), "o")
for name in sorted(os.listdir(d)):
    f = os.path.join(d, name)
    size = str(os.path.getsize(f))
    if name.startswith("ben_"):
        cmd = [ref, "ben", f, "0", size, *name.split("_")[1:], "7", out]
    else:
        cmd = [ref, "table", f, "0", size, "1", out]
    subprocess.run(cmd, check=True)
    h = 0xCBF29CE484222325
    for b in open(out, "rb").read():
        h = (h ^ b) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    print(f"{name} {h:#018x}")
