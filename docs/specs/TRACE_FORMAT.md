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

## Document index sidecar `<trace>.docs` (W7-3)

The binary step format above is unchanged. Document boundaries live in a sidecar file next to the
trace, named `<trace>.docs`. All integers little-endian.

```
file  = magic "CTRD" (4), version u32 (= 1), trace_crc u32, n u64, entry * n, crc u32
entry = id_len u16 (<= 1024), id (UTF-8), start_step u64, len u64, first_token u32
crc   = CRC-32 (same polynomial as the trace) over all bytes before it
```

- `trace_crc` is the CRC stored at the end of the trace file, so a sidecar cannot be paired with a different trace.
- Entries are contiguous: the first starts at step 0, `start_step` of entry i+1 = `start_step + len` of entry i,
  and the lengths sum to the trace `step_count` (`DocIndex::validate`). Doc ids are unique and non-empty.
- Step semantics: step `p` of a document stores `token = tokens[p]` and the teacher top-k of the
  distribution after `tokens[..p]` (the convention `verify_sample` replays). A document of `n` tokens
  yields `n - 1` steps (`len = n - 1`); `tokens[0]` is kept as `first_token`, so the document is
  `[first_token] ++ step tokens` (`DocIndex::documents`). Documents shorter than 2 tokens have no step and are skipped.
- Recorder: `record_trace(model, docs, top_k, header, path)` (and the model-free `record_trace_with`) runs
  `forward_all` per document, takes the log-softmax (f64 accumulation) of each position, keeps the top-k sorted
  descending (ties by id ascending) and writes both files. Status: [IMPLEMENTED] (synthetic tests only).
