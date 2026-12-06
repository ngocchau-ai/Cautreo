# Tasks ws4 (OPEN '- [ ]', DONE '- [x]', BLOCKED '- [!]')
- [x] W4-1: Python reference (numpy only): per-group sensitivity + QG packer for one safetensors layer; emits JSON bits map
- [x] W4-2: Rust packer: f32 row -> QG{bits,group} with least-squares scale/zero; round-trip error test vs the Python reference vectors
- [x] W4-3: mixed pack writer using `allocate_bits`; reports true bpw INCLUDING scale overhead
- [x] W4-4: `cautreo-quant pack <in.gguf> <out.gguf> --target-bpw 3.5 [--lo --hi --group --block-rows --keep-f16 pat.. --sensitivity weight|act <calib.bin> --report out.json]`. [IMPLEMENTED] Split format: row-block sub-tensors `<name>.qg.<k>` + metadata `cautreo.split.<name>` = [[row_start,row_end,bits],..]; `load_mixed` reads it back. Embedding/lm head default Q8_0, norms F32, true bpw counts every tensor. Quality of the weight-only sensitivity is [HYPOTHESIS] until PPL is measured.
