//! Hidden states + logits of a `qwen4exp` student for the R1 corrector (design:
//! docs/specs/LEARN_R1.md). Runs 4 chunks of 512 tokens exactly as the teacher trace was made
//! (llama-perplexity, ctx 512, chunks 4): chunk `k` is `toks[k*512 .. (k+1)*512]` from the
//! trace header, a fresh state per chunk, and for positions 256..=510 (255 per chunk, the rows
//! llama.cpp saves) we write the logits and the final hidden state h (the lm-head input, d
//! floats).
//!
//! Output (`--out <prefix>`):
//!   <prefix>_hidden.f32   n_rows x d, f32 LE, row-major (the value h of position p-1 for the
//!                         row that scores token p; hidden[255*chunk + (p - 256)])
//!   <prefix>_logits.f32   n_rows x vocab, f32 LE, row-major (raw logits, unnormalised)
//!   <prefix>_meta.json    shapes + rows + the token ids used
//!
//! Usage: cautreo q4hidden <student.gguf> --tokens <trace.bin> --out <prefix> [--threads T]
use crate::source;
use cautreo_models::Model;
use std::io::Write;

const N_CTX: usize = 512;
const N_CHUNK: usize = 4;
/// Scored positions: llama.cpp saves rows for positions `n_ctx/2 .. n_ctx-2` (both inclusive),
/// i.e. 256..=510 -- 255 rows per chunk. Row r scores the token after position `256 + r`; the
/// logits and the lm-head input at position `256 + r` are what predict it.
const P0: usize = 256; // first saved position (n_ctx/2)
const P1: usize = 511; // one past the last saved position (n_ctx-1)

/// Reads the token ids of a llama.cpp `--save-all-logits` file (`_logits_` header).
pub fn read_trace_tokens(path: &str) -> Result<Vec<u32>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if b.len() < 20 || &b[..8] != b"_logits_" {
        return Err(format!("{path}: not a llama.cpp `_logits_` file"));
    }
    let i32le = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (n_ctx, n_vocab, n_chunk) = (i32le(8) as usize, i32le(12) as usize, i32le(16) as usize);
    if n_ctx != N_CTX || n_chunk != N_CHUNK || n_vocab == 0 {
        return Err(format!("{path}: header ctx {n_ctx} chunks {n_chunk} vocab {n_vocab}, want 512/4"));
    }
    let n = n_chunk * n_ctx;
    if b.len() < 20 + 4 * n {
        return Err(format!("{path}: too short for {n} token ids"));
    }
    Ok((0..n).map(|i| i32le(20 + 4 * i) as u32).collect())
}

pub fn cmd_q4hidden(o: &crate::Opts) -> Result<(), String> {
    let path = o.positional.first().ok_or("q4hidden: missing model path")?;
    let trace = o.tokens.as_ref().ok_or("q4hidden: --tokens <trace.bin> is required")?;
    let out = o.out.as_ref().ok_or("q4hidden: --out <prefix> is required")?;
    let src = source::open_source(std::path::Path::new(path))?;
    let toks = read_trace_tokens(trace)?;
    let model = cautreo_models::Qwen4Model::load_with_backend(src, crate::backend(o.threads))?;
    let d = model.config().d_model;
    let vocab = model.config().vocab;
    let n_tok = P1 - P0; // 255 rows per chunk
    let n_rows = N_CHUNK * n_tok;
    let mut fh = std::io::BufWriter::new(
        std::fs::File::create(format!("{out}_hidden.f32")).map_err(|e| format!("{out}_hidden.f32: {e}"))?,
    );
    let mut fl = std::io::BufWriter::new(
        std::fs::File::create(format!("{out}_logits.f32")).map_err(|e| format!("{out}_logits.f32: {e}"))?,
    );
    let t0 = std::time::Instant::now();
    let mut written = 0usize;
    for c in 0..N_CHUNK {
        let seq = &toks[c * N_CTX..(c + 1) * N_CTX];
        let mut st = model.new_state();
        let (logits, hidden) = model.forward_all_with_hidden(seq, st.as_mut())?;
        debug_assert_eq!(logits.len(), N_CTX);
        debug_assert_eq!(hidden.len(), N_CTX);
        // Row r = c * n_tok + (p - P0) is the teacher's row for position p (256..=510): its logits
        // and its lm-head input h are those of position p (predicting the token at p + 1).
        for p in P0..P1 {
            let lg = &logits[p];
            let h = &hidden[p];
            if lg.len() != vocab || h.len() != d {
                return Err(format!("position {p}: logits {} hidden {}, want {vocab}/{d}", lg.len(), h.len()));
            }
            for v in lg {
                fl.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            for v in h {
                fh.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            written += 1;
        }
        eprintln!("q4hidden: chunk {c} done, {written} rows, {:.1}s", t0.elapsed().as_secs_f64());
    }
    fl.flush().map_err(|e| e.to_string())?;
    fh.flush().map_err(|e| e.to_string())?;
    let meta = serde_json::json!({
        "rows": n_rows,
        "d_model": d,
        "vocab": vocab,
        "n_chunk": N_CHUNK,
        "n_ctx": N_CTX,
        "pos_first": P0,
        "pos_last": P1 - 1,
        "hidden_file": format!("{out}_hidden.f32"),
        "logits_file": format!("{out}_logits.f32"),
        "hidden_shape": [n_rows, d],
        "logits_shape": [n_rows, vocab],
        "hidden_dtype": "f32le",
        "logits_dtype": "f32le",
        "hidden_is": "lm head input: hc_mix(&head, res) output, logits = output.weight * h",
        "row_of": "row r = c*255 + (p - 256) is the teacher row for position p (256..510) of chunk c: logits[r] and hidden[r] are the logits / lm-head input h at position p (predicting token p+1)",
        "tokens_file": trace,
        "secs": t0.elapsed().as_secs_f64(),
    });
    std::fs::write(
        format!("{out}_meta.json"),
        serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| format!("{out}_meta.json: {e}"))?;
    println!("{meta}");
    Ok(())
}
