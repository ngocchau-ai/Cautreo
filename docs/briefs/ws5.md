# WS5 pager + MoE  (crate: cautreo-pager, MoE block in cautreo-models)
Goal: MoE routing block; expert residency with `ResidencyPolicy` (EMA-64 default, LRU baseline); co-activation link keys for prefetch and on-disk ordering.
Gate: logits bit-identical with pager on/off; miss rate vs LRU on recorded routing traces; peak RSS measured.
