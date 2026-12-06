# Teacher trace format v1

Status: [IMPLEMENTED] in `crates/cautreo-teach` (`format.rs`). All integers are little-endian.
A trace pins the teacher's top-k log-probabilities to exact weights and tokenizer.

## Layout

```
file   = header step* end crc
header = magic "CTRC" (4 bytes)
         format_version u32 (= 1)
         str weights_sha256     ; 64 lowercase hex
         str tokenizer_sha256   ; 64 lowercase hex
         str teacher_dtype      ; e.g. "bf16", "q8_0"; 1..=256 bytes
         str license            ; must be in the allow-list
         top_k u16              ; 1..=65534
str    = len u16, then len bytes of UTF-8 (len <= 256)
step   = token u32, k u16 (k <= top_k, k != 0xFFFF), k * (id u32, logprob f32)
end    = token u32 (= 0), k u16 (= 0xFFFF), step_count u64
crc    = u32 CRC-32 (IEEE 802.3, poly 0xEDB88320, init/xorout 0xFFFFFFFF)
         over every byte before the crc, magic included
```

The end record is a step whose `k` is the sentinel `0xFFFF`; this lets a recorder stream
steps without knowing the count in advance. Nothing may follow the crc.

## Size per token

`bytes/step = 6 + 8k`. Fixed overhead = header (about 170 bytes) + 18 bytes (end + crc).

| k  | bytes/token |
|----|-------------|
| 8  | 70          |
| 16 | 134         |
| 32 | 262         |

## Validation (reader and writer enforce the same rules)

- magic must be `CTRC`, version must be 1.
- header strings: length capped at 256 before any allocation, valid UTF-8.
- both SHAs: exactly 64 chars of `[0-9a-f]` (uppercase rejected).
- `k <= top_k`; logprobs finite (NaN and infinities rejected) and non-increasing (sorted descending).
- `step_count` in the end record must equal the number of steps read; checksum must match;
  truncation at any byte offset is an error; trailing bytes are an error.
- No allocation depends on an unchecked count: strings are capped, a step buffer is at most
  `8 * top_k` (< 512 KiB), and the step vector grows only as steps are actually read.

## Licence allow-list

Allowed: `Apache-2.0`, `MIT` (exact, case-sensitive). Any other value, including empty,
`GPL-*`, `CC-BY-NC-*`, custom or unknown licences, is rejected with `UnknownLicense` at
write time and at read time. Rationale: plan/07_RISKS (teacher licence may forbid using outputs
to improve other models; only Apache/MIT teachers are shared).

## Acceptance

`accept(header, local_weights_sha, local_tokenizer_sha)` returns `ShaMismatch` unless both SHAs
equal the local ones (and the header is valid). After that, the verifier
(`verify_sample`, W7-2) replays a seeded random sample of positions on local weights and
`passes(report, min_top1, min_overlap)` decides acceptance.
