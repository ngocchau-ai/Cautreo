# Tasks ws4 (OPEN '- [ ]', DONE '- [x]', BLOCKED '- [!]')
- [x] W4-1: Python reference (numpy only): per-group sensitivity + QG packer for one safetensors layer; emits JSON bits map
- [x] W4-2: Rust packer: f32 row -> QG{bits,group} with least-squares scale/zero; round-trip error test vs the Python reference vectors
- [x] W4-3: mixed pack writer using `allocate_bits`; reports true bpw INCLUDING scale overhead
