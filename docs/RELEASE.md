# Releasing (pre-alpha)

All releases are **pre-alpha**: no stability, security or performance guarantees. GitHub Releases are
always created with the `--prerelease` flag and the title suffix `(pre-alpha)`.

## Cut a release

1. Make sure `bash tools/gate.sh` and the `ci` workflow are green on the commit.
2. Dry run: Actions -> `release` -> Run workflow (on the branch). Builds and smoke-tests both
   targets and uploads workflow artifacts only; no GitHub Release is created.
3. Release: `git tag v0.X.Y-pre-alpha && git push origin v0.X.Y-pre-alpha`. The `release` workflow
   builds, smoke-tests, packages, and the `publish` job creates the pre-release with the archives.

Security notes: the workflow uses `permissions: contents: read` by default; only the `publish` job
(tag pushes only) gets `contents: write`, with the default `GITHUB_TOKEN`. No `pull_request_target`,
no other secrets.

## Artifacts

| Target | Archive |
|---|---|
| `x86_64-unknown-linux-gnu` | `cautreo-<ref>-x86_64-unknown-linux-gnu.tar.gz` |
| `x86_64-pc-windows-msvc` | `cautreo-<ref>-x86_64-pc-windows-msvc.zip` |

Each archive holds `cautreo-cli`, `cautreo-quant`, `cautreo-server`, `cautreo-desktop` (`.exe` on
Windows), `LICENSE-APACHE`, `LICENSE-MIT`, `NOTICE` and `README-quickstart.txt`.

## CI checks related to packaging and kernels

- `ci` / `smoke`: starts `cautreo-desktop --synth --no-open --port N`, checks `/health`,
  `/v1/models`, one chat completion, then stops it (Linux + Windows).
- `ci` / `gate`: runs `cautreo cpu` and the kernel tests with `CAUTREO_BACKEND=avx2`; `cautreo cpu`
  exits non-zero if a forced backend was not the one chosen.
- `ci` / `avx512`: native when the runner has `avx512f`, otherwise under Intel SDE (`-spr`).
  The SDE URL (`SDE_URL` in `ci.yml`) comes from Intel's SDE download page and changes per release;
  if the download fails, the step emits a warning and a summary line "AVX-512 tests SKIPPED"
  (the job does not claim a pass for tests it did not run). Test failures fail the job.

Status: workflows are YAML-validated locally; behaviour on GitHub Actions is verified only after push.
