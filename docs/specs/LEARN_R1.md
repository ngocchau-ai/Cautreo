# R1: closed-form low-rank logit corrector

Status: pure math implemented in `crates/cautreo-learn` (`stats`, `linalg`, `r1`). Model integration
(hidden-state capture, vocab subset choice, report JSON) is open under W10-3.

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

## Open (needs model integration)

Capture hidden states in the runtime, build Y from WS7 trace files, write the report JSON, wire the rollback
decision into nps-core.
