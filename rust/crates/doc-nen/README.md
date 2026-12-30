# doc-nen

Reads the 91sLab compressed model formats straight from the mapped file, for any engine.

| Build | Experts | Embedding table |
|---|---|---|
| 12x | `ben`: `BEN` tensors, GGUF types 208..=499 | `table`: `BANG` |
| 6.4x | ordinary GGUF types | `table`: `ZTAB4` |
| 5.3x, 6.1x | ordinary GGUF types | `table`: `ZTAB3` |
| Hy4.1-flash | ordinary GGUF types | `table`: `ZTAB5` |

No dependencies, no threads, no file access, no engine types. The engine keeps its loader, its
scheduler and its kernels for the ordinary types (Q4_K, Q5_K, Q8_0, ...).

## Table

```rust
use doc_nen::table::Table;
// `bytes`: a .z3 / .bg file, or the tensor `doc_nen::TABLE_TENSOR` of a single-file GGUF
let t = Table::open(bytes)?;
let mut row = [0f32; 128];
t.row(bytes, id, &mut row)?; // t.width() values
```

## Experts

```rust
use doc_nen::ben::{route, Cpu, Exec, Experts, Mat};
// once, at load: tensor of n experts, rows x cols weights each (GGUF ne = [cols, rows, n])
let gate = Experts::parse(gate_bytes, n, ff, d)?;
let up = Experts::parse(up_bytes, n, ff, d)?;
let down = Experts::parse(down_bytes, n, d, ff)?;
// per layer and batch: picks = [(token, expert)], out[slot] without the routing weight
let ex = Exec { cpu: Cpu::detect(), threads, run: &|n, f| pool.run(n, f), act: &swiglu };
route(&ex, Mat { index: &gate, bytes: gate_bytes }, Mat { index: &up, bytes: up_bytes },
      Mat { index: &down, bytes: down_bytes }, &picks, &h, &mut out)?;
```

`Lut`, `Experts::mul_wide` and `Experts::mul_down` are the pieces below `route`, for an engine with
its own scheduling. `Experts::byte_range` gives the bytes of one expert for read-ahead and eviction.

## What is guaranteed

* Results are the bits of the C++ reference (`Qwen4-nen`) on the scalar, AVX2 and NEON paths, for
  any batch and any number of threads. The tests compare hashes of the C++ output.
* Every offset and size read from a file is checked first. A damaged or cut file gives an `Error`.
  Damaged *weights* cannot be detected: the formats hold no checksum, so check the file's SHA-256.
* 64-bit little-endian targets. Without AVX2 + FMA + F16C or NEON the scalar path runs, which is
  meant for checks, not for speed.

`cargo test` runs in seconds and needs no model. `kiem/README.md` explains the check against the C++
reference, on synthetic files and on published models.

## Licence

MIT or Apache-2.0, at your option. See `NOTICE` for the origin of the formats.
