# Gemma4 model-source foundation

## BPE compatibility gate

`CT_TOKENIZER_BPE` remains explicitly unsupported until it matches llama.cpp byte-for-byte,
including Unicode pre-tokenization, byte encoding, ordered merge ranks, special-token
parsing, and BOS/EOS policy. Vocabulary lookup plus greedy merging is not an acceptable
fallback.

Read-only golden captured with `llama-tokenize.exe --ids --no-bos` against the real
`vivy-gemma-1beta.Q4_K_M.gguf` artifact:

```
Xin chào Việt Nam 👋
[80315, 36355, 33154, 11774, 155818]
```

The C API returns `CT_SOURCE_UNSUPPORTED`, never approximate IDs, until the full golden
corpus (Vietnamese, combining Unicode, emoji, escapes, code, and JSON) matches.

Real metadata probe (UTF-8 C literal path through `_wfopen`) currently reports:

```
architecture=gemma4 tokenizer_model=llama tokenizer_pre=gemma4
vocab=262144 merges=514906 bos=2 eos=1
add_bos=false add_eos=false token_types=262144 special_tokens=24
add_space_prefix=absent byte_fallback=absent precompiled_charsmap=absent
```

Additional `llama-tokenize --ids --no-bos --no-escape` contract vectors:

```
é vs é — 中文 🚀
[545, 238288, 7728, 1559, 2192, 236743, 55041, 236743, 242015]

line1\nline2\t"quote" \\
[1757, 236770, 236785, 22870, 688, 236778, 236785, 236745, 20263, 621]

{"tool":"calc","args":{"x":42}}
[642, 13205, 236787, 32898, 236764, 5985, 29616, 236781, 236787, 236812, 236778, 1807]

for (int i=0; i<3; ++i) { printf("%d\\n", i); }
[573, 568, 720, 858, 236784, 236771, 236793, 858, 236820, 236800, 236793, 12215,
 236747, 236768, 642, 9006, 77815, 236753, 4084, 236749, 236764, 858, 626, 682]
```

`model_source` opens GGUF metadata without reading or allocating tensor weights. It bounds
metadata bytes and vocabulary entries, loads tokenizer vocabulary, scores, optional merges,
and special token IDs, and rejects truncated, mismatched, or unsupported metadata.

The current executable tokenizer is the SentencePiece/unigram contract used by the Gemma
metadata probe. It performs deterministic maximum-score segmentation after replacing spaces
with the SentencePiece boundary marker. Unknown spans fail unsupported; they are never
silently mapped to invented token IDs. BPE metadata can be inspected, but BPE execution is
unsupported until merge-rank and byte-fallback conformance vectors are added.

Gemma4 is deliberately registered only as metadata/tokenizer capability. The info record
sets `metadata_only=true` and `inference_supported=false`; weight loading and generation
return false and produce no placeholder tokens. Forward kernels remain required.

The real local artifact probes successfully as `architecture=gemma4`, tokenizer tag
`llama` (BPE), 262,144 vocabulary entries, 514,906 merges, and 2,131 tensors. Its metadata
orders merges before the model tag and scores before tokens; the reader accepts this order
while validating final score/vocabulary cardinality. It allocates tokenizer metadata but
does not read the multi-gigabyte tensor payload.

`llama-tokenize.exe` provides external goldens for this exact blob without BOS:

- `Xin chào thế giới 🌉` -> `[80315, 36355, 21121, 32025, 236743, 248561]`
- escaped `A\nB\tC` -> `[562, 107, 236799, 255968, 236780]`

The executable tokenizer intentionally returns `CT_SOURCE_UNSUPPORTED` for this real BPE
model. The precise missing capability is llama.cpp-compatible pre-tokenization regex,
byte-to-token encoding, and ordered merge-rank application. Loading merge strings alone is
not sufficient for exact IDs. These vectors are the acceptance target; the synthetic
SentencePiece Unicode golden remains executable offline today.
