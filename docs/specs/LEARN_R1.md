# R1: closed-form low-rank logit corrector

Status: pure math in `crates/cautreo-learn` (`stats`, `linalg`, `r1`) and the integration in `round.rs`
(`r1_round`: student hidden states via `DecoderModel::forward_all_with_hidden`, teacher trace + doc index, subset
choice, report JSON) are [IMPLEMENTED] and tested on synthetic models. The real-model run is pending.

## Design

- Fixed vocab subset S of m token ids (for example the union of teacher top-k ids over the learning split, or a
  fixed projection chosen before round 1). Only logits on S are corrected; all other logits are untouched.
- Per position: h = final hidden state of the student (d floats), y = teacher logprob minus student logprob on S
  (m floats). Positions without a teacher value for an id in S use a masked/imputed target; the imputation rule is
  a model-integration decision (default: skip that cell by using the student value, y = 0).
- Linear model y ~ h W, W is d x m. Ridge solution on split L only:
  `W = (X^T X + lambda I)^-1 X^T Y`, Cholesky in f64 (`r1::ridge_solve`).
- Sufficient statistics `X^T X (d x d)`, `X^T Y (d x m)`, `n` are additive (`stats::Stats::merge`); traces
  from different users or files combine by summation (tested: merged halves equal the whole within 1e-9).
  Binary file: magic `CTLSTAT1`, d, m, n as u64 LE, then X^T X and X^T Y as f64 LE.
- Rank truncation: eigen-decomposition (cyclic Jacobi, own implementation) of the m x m matrix `W^T W`; with V the
  top-r eigenvectors, `W_r = (W V) V^T = A B` with A d x r, B r x m. This is the best rank-r approximation in
  Frobenius norm (SVD by the right singular vectors). No PRNG needed; Jacobi is O(m^3) per sweep, fine for m up
  to a few thousand offline. For larger m switch to randomized subspace iteration.
- Apply at inference (`Corrector::apply`): `logits[S] += (h A) B`, cost d*r + r*m per token.
- lambda (and rank) are selected on split V by grid on MSE (`select_lambda`); split H is touched once, for the report.
- Gap closure `G = (M_before - M_after) / (M_before - M_teacher)`; `None` when the denominator is zero or
  the value is NaN/inf (`gap_closure`). Negative G means regression and triggers the rollback of the round.

## Metric note

The synthetic tests use M = mean squared logit error to the teacher on S (teacher M = 0). The real gate
metric is perplexity (and task accuracy); the same `gap_closure` function applies once M is computed from the
corrected logits.

## Synthetic evidence (student = teacher + rank-2 linear error of h, noise sigma 0.05, d=16, m=12)

Held-out G: rank 2 = 0.9999, rank 1 = 0.758, full rank = 0.9999. Pure-noise targets with strong lambda: |G| < 0.02.
These are synthetic and say nothing about real models: [HYPOTHESIS] stays open until measured on real traces.

## Round integration (`round.rs`) [IMPLEMENTED, synthetic]

- Documents come from the trace + `<trace>.docs` sidecar (TRACE_FORMAT.md). H = ids in the committed H list;
  the rest are L or V by `assign_default`. L documents only reach the statistics through `GuardedLearner`.
- Subset S: teacher top-k ids over L ranked by total teacher probability mass, capped at `k_vocab_subset`, sorted.
- X = student final hidden state (after output norm) at position p-1; target for step p:
  `d_i = lp_T(i) - s_i` for ids in the teacher top-k, `d_i = lp_T(k-th) - s_i` for other ids of S (the k-th logprob
  is an upper bound of the unseen value; the spec default of 0 would bias the slope toward 0), then centred:
  `y_i = d_i - mean_S d` (a shift common to all ids does not change a softmax).
- Metric M = mean over positions of KL(q_T || q_S), q_T = teacher top-k logprobs renormalised over the k ids,
  q_S = softmax of the (corrected) student logits at the same ids. M_teacher = 0, so
  G = (M_before - M_after) / M_before. (rank, lambda) are selected on V by the same M; if no candidate beats
  M_V_before the round is rolled back (no corrector, G = 0). H is evaluated once, after selection.
- Report: bench-schema JSON (`R1Report::to_json`), label MEASURED only for real runs; `examples/r1_round.rs` is the CLI.
- Synthetic evidence [IMPLEMENTED]: teacher = synthetic llama A (d=32, vocab 48, top-k 8), student = A with a rank-2
  perturbed lm head; G on H = 0.992 (M 2.69 -> 0.022, rank 2). Test `heldout_documents_never_reach_the_learner`
  shows that corrupting every H document leaves subset, corrector, rank and lambda unchanged.
  Real-model number: [HYPOTHESIS] until `notebooks/learn/r1_round_kaggle.py` has run.

## Open

Run on a real teacher/student pair, wire the rollback
decision into nps-core.
