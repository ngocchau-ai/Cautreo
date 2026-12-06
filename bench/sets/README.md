# Learning splits (L / V / H)

Protocol implemented in `crates/cautreo-learn/src/split.rs`.

- Unit of splitting is the document id (string), never a position or a sentence, so no text leaks across splits.
- `bucket = fnv1a64(id bytes) % 100`
  - `0..80` -> **L** (learn: statistics, fits)
  - `80..90` -> **V** (select: lambda, rank, rollback decision)
  - `90..100` -> **H** (held-out: reported once per round, never read by learner code)
- The split is a pure function of the id, so it is reproducible and needs no stored assignment for L/V.
- `heldout_H.txt` lists the H ids: one id per line, sorted, unique, `#` lines are comments. It is committed
  before round 1 and never edited afterwards (append-only only if new documents are added to the corpus).
- Enforcement:
  - `split::assert_no_heldout(input_doc_ids, &h)` returns `Err(HeldOutLeak)` on the first H document.
  - `split::GuardedLearner::observe(doc_id, x, y)` is the only way documents reach the statistics and calls
    the guard on every input; a refused document adds nothing.
  - A unit test checks that every id in the committed `heldout_H.txt` is H under the protocol.
- The real document ids come from the cloud notebook that builds the corpus; this directory currently holds
  the format and an empty list.
