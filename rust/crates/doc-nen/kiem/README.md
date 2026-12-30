# Check against the C++ reference

`doi_chieu.cpp` calls the published C++ headers and writes raw `f32` results; `tests/` and
`examples/doi_chieu.rs` compare them bit for bit.

1. Take `bang.h`, `tra.h`, `tra2.h`, `tra_cb.h`, `ztab.h`, `codec.h`, `codec4.h` and `codec5.h` from
   the source patch that ships with Qwen4-nen and put them in one directory `REF`.
2. `g++ -O2 -std=c++17 -mavx2 -mfma -mf16c -I REF kiem/doi_chieu.cpp -o doi_chieu_cpp`

**Synthetic samples** (the constants in `tests/ben.rs` and `tests/table.rs`):

```
mkdir mau
DOC_NEN_OUT=$PWD/mau cargo test -- --ignored
python3 kiem/mau.py ./doi_chieu_cpp mau
```

**A real tensor**, by its offset and size in the GGUF file:

```
./doi_chieu_cpp ben <file> <offset> <size> <experts> <rows> <cols> <seed> ref.bin
cargo run --release --example doi_chieu -- ben <file> <offset> <size> <experts> <rows> <cols> <seed> ref.bin
```

**A whole `.z3` table**: `cargo run --release --example van_tay -- <file>` prints the fingerprint that
`z3run --check` prints.
