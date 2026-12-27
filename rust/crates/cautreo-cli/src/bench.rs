//! `cautreo membw` (STREAM-like memory bandwidth) and `cautreo bench` (decode/prefill tok/s
//! against the memory-bandwidth ceiling, plan/01 goal B). Pure std.
use super::{cpu_features, cpu_name, git_commit, model_label, ram_gb, today, Opts};
use cautreo_formats::{MetaValue, ModelSource};
use cautreo_models::{AttnKind, DecoderModel, LayerPlan, Model, ModelConfig, Qwen4Model};
use cautreo_runtime::{Sampler, SamplerConfig};
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

// ---------------------------------------------------------------- membw

/// Sustained bandwidth in GB/s (1e9 bytes per second). `read` is the one used for the ceiling.
#[derive(Clone, Copy, Debug)]
pub struct MemBw {
    pub read: f64,
    pub copy: f64,
    pub triad: f64,
}

/// Fills `buf` in parallel so every page is touched (and first-touched by its reader's thread).
fn par_fill(buf: &mut [u64], threads: usize, salt: u64) {
    let ch = buf.len().div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for (ci, c) in buf.chunks_mut(ch).enumerate() {
            s.spawn(move || {
                let base = (ci * ch) as u64;
                for (i, x) in c.iter_mut().enumerate() {
                    *x = (base + i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt;
                }
            });
        }
    });
}

fn read_pass(buf: &[u64], threads: usize) -> f64 {
    let ch = buf.len().div_ceil(threads.max(1)).max(1);
    let t0 = Instant::now();
    let sum = std::thread::scope(|s| {
        let hs: Vec<_> = buf
            .chunks(ch)
            .map(|c| {
                s.spawn(move || {
                    let mut acc = [0u64; 8];
                    let (blocks, rest) = c.as_chunks::<8>();
                    for blk in blocks {
                        for (a, x) in acc.iter_mut().zip(blk) {
                            *a = a.wrapping_add(*x);
                        }
                    }
                    let tail = rest.iter().fold(0u64, |a, x| a.wrapping_add(*x));
                    acc.iter().fold(tail, |a, x| a.wrapping_add(*x))
                })
            })
            .collect();
        hs.into_iter()
            .fold(0u64, |a, h| a.wrapping_add(h.join().unwrap_or(0)))
    });
    black_box(sum);
    t0.elapsed().as_secs_f64()
}

fn copy_pass(dst: &mut [u64], src: &[u64], threads: usize) -> f64 {
    let ch = src.len().div_ceil(threads.max(1)).max(1);
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for (d, c) in dst.chunks_mut(ch).zip(src.chunks(ch)) {
            s.spawn(move || d.copy_from_slice(c));
        }
    });
    black_box(&dst);
    t0.elapsed().as_secs_f64()
}

fn triad_pass(a: &mut [u64], b: &[u64], c: &[u64], threads: usize) -> f64 {
    let ch = a.len().div_ceil(threads.max(1)).max(1);
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for ((a, b), c) in a.chunks_mut(ch).zip(b.chunks(ch)).zip(c.chunks(ch)) {
            s.spawn(move || {
                for ((x, y), z) in a.iter_mut().zip(b).zip(c) {
                    *x = y.wrapping_add(z.wrapping_mul(3));
                }
            });
        }
    });
    black_box(&a);
    t0.elapsed().as_secs_f64()
}

/// Read bandwidth over `elems` u64 values (best of `repeats` after one warm-up pass).
pub fn measure_read(elems: usize, threads: usize, repeats: usize) -> f64 {
    let mut buf = vec![0u64; elems.max(64)];
    par_fill(&mut buf, threads, 1);
    read_pass(&buf, threads);
    let best = (0..repeats.max(1))
        .map(|_| read_pass(&buf, threads))
        .fold(f64::INFINITY, f64::min);
    (buf.len() * 8) as f64 / best.max(1e-9) / 1e9
}

/// STREAM-like read / copy / triad. The read buffer has `elems` values; copy and triad use
/// arrays a quarter of that size (so the total footprint is about 1.75x the read buffer).
pub fn measure_membw(elems: usize, threads: usize, repeats: usize) -> MemBw {
    let read = measure_read(elems, threads, repeats);
    let n = (elems / 4).max(64);
    let (mut a, mut b, mut c) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
    par_fill(&mut a, threads, 2);
    par_fill(&mut b, threads, 3);
    par_fill(&mut c, threads, 4);
    copy_pass(&mut a, &b, threads);
    triad_pass(&mut a, &b, &c, threads);
    let reps = repeats.max(1);
    let tc = (0..reps)
        .map(|_| copy_pass(&mut a, &b, threads))
        .fold(f64::INFINITY, f64::min);
    let tt = (0..reps)
        .map(|_| triad_pass(&mut a, &b, &c, threads))
        .fold(f64::INFINITY, f64::min);
    MemBw {
        read,
        copy: (16 * n) as f64 / tc.max(1e-9) / 1e9,
        triad: (24 * n) as f64 / tt.max(1e-9) / 1e9,
    }
}

pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

pub fn cmd_membw(o: &Opts) -> Result<(), String> {
    let threads = if o.threads_set {
        o.threads
    } else {
        default_threads()
    };
    let mb = o.mb.unwrap_or(1024);
    let r = measure_membw(mb * 1024 * 1024 / 8, threads, 5);
    println!("threads: {threads}");
    println!("buffer_mb: {mb}");
    println!("read_gb_s: {:.2}", r.read);
    println!("copy_gb_s: {:.2}", r.copy);
    println!("triad_gb_s: {:.2}", r.triad);
    Ok(())
}

// ---------------------------------------------------------------- accounting

/// Bytes that must stream from memory to produce one token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BytesPerToken {
    /// All weight tensors touched per token (layers + output head + one embedding row).
    pub weights: u64,
    /// KV cache read by attention at the given context length.
    pub kv: u64,
}

impl BytesPerToken {
    pub fn total(&self) -> u64 {
        self.weights + self.kv
    }
}

/// `weights` = sum of byte sizes of every tensor, except that `token_embd.weight` counts one row
/// (`len / vocab`) when an `output.weight` head exists and the whole matrix when embeddings are
/// tied (the head then reads all of it); MoE expert stacks (`*_exps*`) count `top_k / n_experts`.
/// `kv` = per KV layer `2 * n_kv_heads * head_dim * positions * 4` bytes (the cache is f32),
/// with `positions = ctx` (full) or `min(ctx, window)` (sliding); linear layers read no KV.
pub fn bytes_per_token(
    src: &dyn ModelSource,
    cfg: &ModelConfig,
    plan: &LayerPlan,
    ctx: usize,
) -> BytesPerToken {
    let has_head = src.tensors().iter().any(|t| t.name == "output.weight");
    let mut weights = 0u64;
    for t in src.tensors() {
        weights += if t.name == "token_embd.weight" {
            if has_head {
                t.len / cfg.vocab.max(1) as u64
            } else {
                t.len
            }
        } else if let (true, Some(m)) = (t.name.contains("_exps"), &cfg.moe) {
            t.len * m.top_k as u64 / m.n_experts.max(1) as u64
        } else {
            t.len
        };
    }
    let per_pos = 2 * (cfg.n_kv_heads * cfg.head_dim * 4) as u64;
    let kv = plan
        .kinds
        .iter()
        .map(|k| match k {
            AttnKind::Full => ctx as u64,
            AttnKind::Sliding(w) => ctx.min(*w) as u64,
            AttnKind::Linear => 0,
        })
        .sum::<u64>()
        * per_pos;
    BytesPerToken { weights, kv }
}

pub fn ceiling_tok_s(mem_bw_gb_s: f64, b: &BytesPerToken) -> f64 {
    if b.total() == 0 {
        return 0.0;
    }
    mem_bw_gb_s * 1e9 / b.total() as f64
}

/// (true bits per weight over all tensors, dtype of the largest tensor).
pub fn weight_stats(src: &dyn ModelSource) -> (f64, String) {
    let (mut elems, mut bytes) = (0f64, 0f64);
    let mut largest = (0usize, String::new());
    for t in src.tensors() {
        let n: usize = t.shape.iter().product();
        elems += n as f64;
        bytes += t.len as f64;
        if n > largest.0 {
            largest = (n, format!("{:?}", t.dtype));
        }
    }
    let bpw = if elems > 0.0 {
        bytes * 8.0 / elems
    } else {
        0.0
    };
    (bpw, largest.1)
}

// ---------------------------------------------------------------- peak RSS

/// Peak resident set (working set) of this process in GB, `None` where unsupported.
pub fn peak_rss_gb() -> Option<f64> {
    peak_rss_bytes().map(|b| b as f64 / 1e9)
}

#[cfg(target_os = "linux")]
fn peak_rss_bytes() -> Option<u64> {
    let t = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: u64 = t
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kb * 1024)
}

#[cfg(windows)]
fn peak_rss_bytes() -> Option<u64> {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(h: isize, p: *mut ProcessMemoryCounters, cb: u32) -> i32;
    }
    let mut c = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    // SAFETY: `c` is a valid, writable, correctly laid out PROCESS_MEMORY_COUNTERS (repr(C),
    // `cb` = its size); GetCurrentProcess returns a pseudo-handle that needs no closing.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (ok != 0).then_some(c.peak_working_set_size as u64)
}

#[cfg(not(any(target_os = "linux", windows)))]
fn peak_rss_bytes() -> Option<u64> {
    None
}

// ---------------------------------------------------------------- bench

pub struct Measured {
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub bytes: BytesPerToken,
    pub ctx: usize,
    pub n_decode: usize,
    pub prompt_len: usize,
    pub peak_rss_gb: Option<f64>,
}

/// Warm-up, then one timed prefill of `prompt_len` tokens and `n` greedy decode steps.
/// KV bytes use the mean context seen while decoding: `prompt_len + ceil(n / 2)`.
pub fn run_bench<S: ModelSource + Send + Sync>(
    model: &DecoderModel<S>,
    prompt_len: usize,
    n: usize,
) -> Result<Measured, String> {
    let cfg = model.config();
    if prompt_len == 0 || n == 0 {
        return Err("bench: --prompt-len and -n must be >= 1".into());
    }
    if prompt_len + n > cfg.max_ctx {
        return Err(format!(
            "bench: prompt-len + n = {} exceeds the model context {}",
            prompt_len + n,
            cfg.max_ctx
        ));
    }
    let prompt: Vec<u32> = (0..prompt_len)
        .map(|i| ((i * 7 + 3) % cfg.vocab.max(1)) as u32)
        .collect();
    // Greedy decode of `steps` tokens from the current state; returns the elapsed seconds.
    let decode = |state: &mut dyn cautreo_models::State, steps: usize| -> Result<f64, String> {
        let mut sampler = Sampler::new(SamplerConfig::greedy());
        let mut logits = model.forward(&prompt[prompt.len() - 1..], state)?;
        let t0 = Instant::now();
        for _ in 0..steps {
            let tok = sampler.sample(&logits)?;
            logits = model.forward(&[tok], state)?;
        }
        black_box(&logits);
        Ok(t0.elapsed().as_secs_f64())
    };
    // Warm-up (page cache, thread start-up, caches) on a throwaway state.
    let mut warm = model.new_state();
    model.forward(&prompt, warm.as_mut())?;
    decode(warm.as_mut(), n.min(4))?;
    drop(warm);

    let mut state = model.new_state();
    let t0 = Instant::now();
    black_box(model.forward(&prompt, state.as_mut())?);
    let prefill_s = t0.elapsed().as_secs_f64();
    let decode_s = decode(state.as_mut(), n)?;

    let ctx = prompt_len + n.div_ceil(2);
    let src = model.source();
    let plan = LayerPlan::from_source(src, cfg.n_layers)?;
    Ok(Measured {
        decode_tok_s: n as f64 / decode_s.max(1e-9),
        prefill_tok_s: prompt_len as f64 / prefill_s.max(1e-9),
        bytes: bytes_per_token(src, cfg, &plan, ctx),
        ctx,
        n_decode: n,
        prompt_len,
        peak_rss_gb: peak_rss_gb(),
    })
}

// ---------------------------------------------------------------- qwen4 bench

/// Attention plan of a `qwen4exp` model: `attention.recurrent_layers` marks the gated
/// DeltaNet layers (linear attention); every other layer is full attention.
pub fn q4_plan(src: &dyn ModelSource, n_layers: usize) -> Result<LayerPlan, String> {
    let rec: Vec<i64> = match src.meta("qwen4exp.attention.recurrent_layers") {
        Some(v) => match v.ints() {
            Some(v) => v,
            // Some converters write the flags as an array of bools.
            None => match v {
                MetaValue::Array(a) => a
                    .iter()
                    .map(|x| match x {
                        MetaValue::Int(i) => Some(*i),
                        MetaValue::Bool(b) => Some(*b as i64),
                        _ => None,
                    })
                    .collect::<Option<Vec<i64>>>()
                    .ok_or("`qwen4exp.attention.recurrent_layers` is not an integer array")?,
                _ => return Err("`qwen4exp.attention.recurrent_layers` is not an integer array".into()),
            },
        },
        None => vec![0; n_layers],
    };
    if rec.len() < n_layers {
        return Err(format!(
            "`attention.recurrent_layers` has {} entries, model has {n_layers} layers",
            rec.len()
        ));
    }
    let kinds: Vec<AttnKind> = (0..n_layers)
        .map(|i| if rec[i] != 0 { AttnKind::Linear } else { AttnKind::Full })
        .collect();
    let linear = if kinds.contains(&AttnKind::Linear) {
        let need = |k: &str| -> Result<usize, String> {
            match src.meta(&format!("qwen4exp.{k}")) {
                Some(MetaValue::Int(v)) if *v > 0 => Ok(*v as usize),
                o => Err(format!("qwen4exp: metadata `{k}`: {o:?}")),
            }
        };
        let n_v = need("ssm.time_step_rank")?;
        let inner = need("ssm.inner_size")?;
        Some(cautreo_models::LinearShape {
            n_k_heads: need("ssm.group_count")?,
            n_v_heads: n_v,
            d_k: need("ssm.state_size")?,
            d_v: inner / n_v,
            conv_kernel: need("ssm.conv_kernel")?,
            v_tiled: true,
        })
    } else {
        None
    };
    Ok(LayerPlan { kinds, linear })
}

/// Bytes per token of a `qwen4exp` model (Qwen4Model).
///
/// `weights` = every tensor read per token: MoE expert stacks count `top_k / n_experts`, the
/// tied-free `token_embd` counts one row, the PLE table (`per_layer_token_embd`) counts the
/// `(ngram - 1) * heads_per_ngram` rows gathered per token, and tensors of the MTP block
/// (`blk.<n_layers>.*`, not run by Qwen4Model) count 0.
/// `kv` = full-attention layers `2 * n_kv_heads * head_dim * 2` bytes (u16 cache) per position,
/// plus the recurrent state of each linear layer (`n_v * d_k * d_v` f32) read and written every
/// token.
pub fn q4_bytes_per_token(
    src: &dyn ModelSource,
    cfg: &ModelConfig,
    plan: &LayerPlan,
    ctx: usize,
) -> BytesPerToken {
    let meta_int = |k: &str| match src.meta(k) {
        Some(MetaValue::Int(v)) => Some(*v),
        _ => None,
    };
    let n_ple_rows = match (meta_int("qwen4exp.ple.ngram_size"), meta_int("qwen4exp.ple.heads_per_ngram")) {
        (Some(a), Some(b)) if a > 1 && b > 0 => ((a - 1) * b) as usize,
        _ => 0,
    };
    let ple_row = |t: &cautreo_formats::TensorInfo| -> u64 {
        let rows = t.shape.first().copied().unwrap_or(1).max(1) as u64;
        let row = if rows > 1 { t.len / rows } else { t.len };
        row * n_ple_rows as u64
    };
    let mut weights = 0u64;
    for t in src.tensors() {
        // MTP block: blk.<n_layers> and above are loaded but never run.
        let blk = t
            .name
            .strip_prefix("blk.")
            .and_then(|r| r.split('.').next())
            .and_then(|v| v.parse::<usize>().ok());
        if blk.is_some_and(|b| b >= cfg.n_layers) {
            continue;
        }
        weights += if t.name == "token_embd.weight" {
            t.len / cfg.vocab.max(1) as u64
        } else if t.name == "per_layer_token_embd.weight" {
            ple_row(t)
        } else if let (true, Some(m)) = (t.name.contains("_exps."), &cfg.moe) {
            t.len * m.top_k as u64 / m.n_experts.max(1) as u64
        } else {
            t.len
        };
    }
    let kv_per_pos = 2 * (cfg.n_kv_heads * cfg.head_dim * 2) as u64;
    let mut kv = 0u64;
    for k in &plan.kinds {
        kv += match k {
            AttnKind::Full => ctx as u64 * kv_per_pos,
            AttnKind::Sliding(w) => ctx.min(*w) as u64 * kv_per_pos,
            AttnKind::Linear => plan
                .linear
                .as_ref()
                .map_or(0, |sh| (sh.n_v_heads * sh.d_k * sh.d_v * 4 * 2) as u64),
        };
    }
    BytesPerToken { weights, kv }
}

/// Warm-up, then one timed prefill of `prompt_len` tokens and `n` greedy decode steps on a
/// `qwen4exp` model (`Qwen4Model` + `Model::forward`, the same path `run` / `CAUTREO_TIMING`
/// uses; `forward_each` is its token-by-token core and `forward` batches prefill chunks).
pub fn run_bench_q4<S: ModelSource + Send + Sync>(
    model: &Qwen4Model<S>,
    prompt_len: usize,
    n: usize,
) -> Result<Measured, String> {
    let cfg = model.config();
    if prompt_len == 0 || n == 0 {
        return Err("bench: --prompt-len and -n must be >= 1".into());
    }
    if prompt_len + n > cfg.max_ctx {
        return Err(format!(
            "bench: prompt-len + n = {} exceeds the model context {}",
            prompt_len + n,
            cfg.max_ctx
        ));
    }
    let prompt: Vec<u32> = (0..prompt_len)
        .map(|i| ((i * 7 + 3) % cfg.vocab.max(1)) as u32)
        .collect();
    // Greedy decode of `steps` tokens from `logits`; returns (seconds, last logits).
    let decode = |state: &mut dyn cautreo_models::State, mut logits: Vec<f32>, steps: usize| -> Result<(f64, Vec<f32>), String> {
        let mut sampler = Sampler::new(SamplerConfig::greedy());
        let t0 = Instant::now();
        for _ in 0..steps {
            let tok = sampler.sample(&logits)?;
            logits = model.forward(&[tok], state)?;
        }
        black_box(&logits);
        Ok((t0.elapsed().as_secs_f64(), logits))
    };
    // Warm-up (page cache, thread start-up, caches) on a throwaway state.
    let mut warm = model.new_state();
    let wl = model.forward(&prompt, warm.as_mut())?;
    drop(decode(warm.as_mut(), wl, n.min(4))?);
    drop(warm);

    let mut state = model.new_state();
    let t0 = Instant::now();
    let logits = black_box(model.forward(&prompt, state.as_mut())?);
    let prefill_s = t0.elapsed().as_secs_f64();
    let (decode_s, _) = decode(state.as_mut(), logits, n)?;

    let ctx = prompt_len + n.div_ceil(2);
    let src = model.source();
    let plan = q4_plan(src, cfg.n_layers)?;
    Ok(Measured {
        decode_tok_s: n as f64 / decode_s.max(1e-9),
        prefill_tok_s: prompt_len as f64 / prefill_s.max(1e-9),
        bytes: q4_bytes_per_token(src, cfg, &plan, ctx),
        ctx,
        n_decode: n,
        prompt_len,
        peak_rss_gb: peak_rss_gb(),
    })
}

pub struct ReportCtx<'a> {
    pub name: &'a str,
    pub model_id: &'a str,
    pub weights_sha256: &'a str,
    pub dtype: &'a str,
    pub true_bpw: f64,
    pub threads: usize,
    pub runner_kind: &'a str,
    pub mem_bw_gb_s: f64,
    pub command: String,
}

/// Bench-schema JSON (bench/schema.json), label MEASURED.
pub fn report_json(m: &Measured, c: &ReportCtx<'_>) -> serde_json::Value {
    let ceiling = ceiling_tok_s(c.mem_bw_gb_s, &m.bytes);
    let ratio = if ceiling > 0.0 {
        m.decode_tok_s / ceiling
    } else {
        0.0
    };
    // `bytes_per_token` can exceed 2^53 on models with a huge embedding table (qwen4exp PLE);
    // serialize those as JSON numbers from their decimal text so the schema's "number" holds.
    let mut metrics = serde_json::Map::new();
    let mut num = |k: &str, v: f64| {
        metrics.insert(
            k.into(),
            serde_json::from_str(&format!("{v}")).unwrap_or(serde_json::Value::Null),
        );
    };
    num("tok_s", m.decode_tok_s);
    num("prefill_tok_s", m.prefill_tok_s);
    num("ceiling_tok_s", ceiling);
    num("mem_bw_gb_s", c.mem_bw_gb_s);
    num("ratio_to_ceiling", ratio);
    if let Some(rss) = m.peak_rss_gb {
        num("peak_rss_gb", rss);
    }
    // integer counters go in as JSON integers (u64), exact past 2^53, never through f64
    for (k, v) in [
        ("bytes_per_token", m.bytes.total()),
        ("weight_bytes_per_token", m.bytes.weights),
        ("kv_bytes_per_token", m.bytes.kv),
        ("ctx_len", m.ctx as u64),
        ("prompt_len", m.prompt_len as u64),
        ("decode_tokens", m.n_decode as u64),
    ] {
        metrics.insert(k.into(), serde_json::Value::from(v));
    }
    serde_json::json!({
        "schema": 1,
        "name": c.name,
        "date": today(),
        "commit": git_commit(),
        "runner": {
            "os": std::env::consts::OS,
            "cpu": cpu_name(),
            "features": cpu_features(),
            "threads": c.threads,
            "ram_gb": ram_gb(),
            "kind": c.runner_kind,
        },
        "model": {
            "id": c.model_id,
            "weights_sha256": c.weights_sha256,
            "dtype": c.dtype,
            "true_bpw": c.true_bpw,
        },
        "metrics": metrics,
        "command": c.command,
        "label": "MEASURED",
    })
}

/// `synth` or `synth:<arch>` selects the in-process synthetic model (smoke tests, no file).
fn synth_arch(path: &str) -> Option<&str> {
    match path {
        "synth" => Some("llama"),
        _ => path.strip_prefix("synth:"),
    }
}

fn finish<S: ModelSource + Send + Sync>(
    model: &DecoderModel<S>,
    label: &str,
    o: &Opts,
    argv: &[String],
) -> Result<(), String> {
    let kind = o.runner_kind.as_deref().unwrap_or("local-dev");
    if !["cloud", "workstation", "local-dev"].contains(&kind) {
        return Err(format!(
            "--runner-kind `{kind}`: want cloud|workstation|local-dev"
        ));
    }
    let m = run_bench(model, o.prompt_len.unwrap_or(32), o.n.unwrap_or(128))?;
    // Measured after the run so its buffer does not inflate the peak RSS above.
    let bw = match o.mem_bw {
        Some(b) => b,
        None => measure_read(o.mb.unwrap_or(512) * 1024 * 1024 / 8, o.threads, 5),
    };
    let src = model.source();
    let (bpw, dtype) = weight_stats(src);
    let report = report_json(
        &m,
        &ReportCtx {
            name: &format!("bench_{label}"),
            model_id: label,
            weights_sha256: src.weights_sha256(),
            dtype: &dtype,
            true_bpw: bpw,
            threads: o.threads,
            runner_kind: kind,
            mem_bw_gb_s: bw,
            command: format!("cautreo {}", argv.join(" ")),
        },
    );
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    println!("{text}");
    if let Some(out) = &o.out {
        std::fs::write(out, format!("{text}\n")).map_err(|e| format!("{out}: {e}"))?;
    }
    Ok(())
}

fn finish_q4(
    model: &Qwen4Model<super::source::AnySource>,
    label: &str,
    o: &Opts,
    argv: &[String],
) -> Result<(), String> {
    let kind = o.runner_kind.as_deref().unwrap_or("local-dev");
    if !["cloud", "workstation", "local-dev"].contains(&kind) {
        return Err(format!(
            "--runner-kind `{kind}`: want cloud|workstation|local-dev"
        ));
    }
    let m = run_bench_q4(model, o.prompt_len.unwrap_or(32), o.n.unwrap_or(128))?;
    let bw = match o.mem_bw {
        Some(b) => b,
        None => measure_read(o.mb.unwrap_or(512) * 1024 * 1024 / 8, o.threads, 5),
    };
    let src = model.source();
    let (bpw, dtype) = weight_stats(src);
    let report = report_json(
        &m,
        &ReportCtx {
            name: &format!("bench_{label}"),
            model_id: label,
            weights_sha256: src.weights_sha256(),
            dtype: &dtype,
            true_bpw: bpw,
            threads: o.threads,
            runner_kind: kind,
            mem_bw_gb_s: bw,
            command: format!("cautreo {}", argv.join(" ")),
        },
    );
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    println!("{text}");
    if let Some(out) = &o.out {
        std::fs::write(out, format!("{text}\n")).map_err(|e| format!("{out}: {e}"))?;
    }
    Ok(())
}

pub fn cmd_bench(o: &Opts, argv: &[String]) -> Result<(), String> {
    use cautreo_models::testutil::{SynthModel, SynthSpec};
    let path = o.positional.first().ok_or("bench: missing model path")?;
    if let Some(arch) = synth_arch(path) {
        let model = DecoderModel::load_with_backend(
            SynthModel::build(&SynthSpec::tiny(arch)),
            super::backend(o.threads),
        )?;
        return finish(&model, &format!("synth-{arch}"), o, argv);
    }
    let p = Path::new(path);
    let src = super::source::open_source(p)?;
    let is_q4 = matches!(
        src.meta("general.architecture"),
        Some(MetaValue::Str(a)) if a == "qwen4exp"
    );
    if is_q4 {
        let model = Qwen4Model::load_with_backend(src, super::backend(o.threads))?;
        return finish_q4(&model, &model_label(p), o, argv);
    }
    let model = DecoderModel::load_with_backend(src, super::backend(o.threads))?;
    finish(&model, &model_label(p), o, argv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cautreo_models::testutil::{SynthModel, SynthSpec};

    fn plan_of(m: &SynthModel, cfg: &ModelConfig) -> LayerPlan {
        LayerPlan::from_source(m, cfg.n_layers).unwrap()
    }

    #[test]
    fn bytes_per_token_matches_hand_computation() {
        // tiny llama: d=32, heads 4/2 kv, head_dim 8, ffn 64, vocab 48, 2 layers, all F32.
        // per layer: wq 32*32 + wk 16*32 + wv 16*32 + wo 32*32 + gate 64*32 + up 64*32
        //            + down 32*64 + 2 norms of 32 = 9280 elems.
        // total elems = 2*9280 + out_norm 32 + output 48*32 + one embedding row 32 = 20160.
        let synth = SynthModel::build(&SynthSpec::tiny("llama"));
        let model = DecoderModel::load(SynthModel::build(&SynthSpec::tiny("llama"))).unwrap();
        let cfg = model.config();
        let b = bytes_per_token(&synth, cfg, &plan_of(&synth, cfg), 10);
        assert_eq!(b.weights, 20160 * 4);
        // kv: 2 layers * 2 (K,V) * (2 kv heads * 8) * 10 positions * 4 bytes = 2560.
        assert_eq!(b.kv, 2560);
        assert_eq!(b.total(), 80640 + 2560);
    }

    #[test]
    fn tied_embeddings_read_the_whole_matrix() {
        let mut spec = SynthSpec::tiny("llama");
        spec.tie_embeddings = true;
        let synth = SynthModel::build(&spec);
        let model = DecoderModel::load(SynthModel::build(&spec)).unwrap();
        let cfg = model.config();
        let b = bytes_per_token(&synth, cfg, &plan_of(&synth, cfg), 0);
        // 2*9280 + out_norm 32 + full embedding 48*32 = 20128 elems.
        assert_eq!(b.weights, 20128 * 4);
        assert_eq!(b.kv, 0);
    }

    #[test]
    fn ceiling_formula() {
        let b = BytesPerToken {
            weights: 900,
            kv: 100,
        };
        assert_eq!(ceiling_tok_s(10.0, &b), 1e7);
        assert_eq!(
            ceiling_tok_s(10.0, &BytesPerToken { weights: 0, kv: 0 }),
            0.0
        );
    }

    #[test]
    fn membw_is_positive_and_finite_on_a_tiny_buffer() {
        for threads in [1, 3] {
            let r = measure_membw(1 << 14, threads, 2);
            for v in [r.read, r.copy, r.triad] {
                assert!(v.is_finite() && v > 0.0, "{v}");
            }
        }
    }

    #[test]
    fn bench_report_has_every_required_schema_field() {
        let model = DecoderModel::load(SynthModel::build(&SynthSpec::tiny("qwen3"))).unwrap();
        let m = run_bench(&model, 8, 6).unwrap();
        assert!(m.decode_tok_s > 0.0 && m.prefill_tok_s > 0.0);
        let src = model.source();
        let (bpw, dtype) = weight_stats(src);
        let j = report_json(
            &m,
            &ReportCtx {
                name: "bench_test",
                model_id: "synth",
                weights_sha256: src.weights_sha256(),
                dtype: &dtype,
                true_bpw: bpw,
                threads: 1,
                runner_kind: "local-dev",
                mem_bw_gb_s: 10.0,
                command: "cautreo bench synth".into(),
            },
        );
        // bench/check_results.py rules.
        for k in [
            "schema", "name", "date", "commit", "runner", "metrics", "command", "label",
        ] {
            assert!(j.get(k).is_some(), "missing {k}");
        }
        assert_eq!(j["schema"], 1);
        assert_eq!(j["label"], "MEASURED");
        assert_eq!(j["date"].as_str().unwrap().len(), 10);
        assert!(!j["command"].as_str().unwrap().trim().is_empty());
        for k in ["os", "cpu", "features", "threads", "ram_gb", "kind"] {
            assert!(j["runner"].get(k).is_some(), "runner.{k}");
        }
        for k in ["id", "weights_sha256", "dtype", "true_bpw"] {
            assert!(j["model"].get(k).is_some(), "model.{k}");
        }
        for k in [
            "tok_s",
            "prefill_tok_s",
            "ceiling_tok_s",
            "mem_bw_gb_s",
            "ratio_to_ceiling",
        ] {
            assert!(j["metrics"][k].as_f64().is_some(), "metrics.{k}");
        }
        let ratio = j["metrics"]["ratio_to_ceiling"].as_f64().unwrap();
        let want = m.decode_tok_s / j["metrics"]["ceiling_tok_s"].as_f64().unwrap();
        assert!((ratio - want).abs() < 1e-9);
    }

    #[test]
    fn bench_rejects_overlong_runs() {
        let model = DecoderModel::load(SynthModel::build(&SynthSpec::tiny("llama"))).unwrap();
        assert!(run_bench(&model, 60, 10).is_err());
        assert!(run_bench(&model, 0, 10).is_err());
    }

    /// Minimal `qwen4exp` source: 4 layers (3 linear + 1 full), MTP block 4 (never run),
    /// 256 experts with top_k 8, a tied-free embedding, a PLE table of 100 rows x 8 bytes.
    struct FakeQ4;

    const FAKE_Q4_META: [(&str, i64); 8] = [
        ("qwen4exp.ple.ngram_size", 3),
        ("qwen4exp.ple.heads_per_ngram", 2),
        ("qwen4exp.ssm.time_step_rank", 2),
        ("qwen4exp.ssm.inner_size", 16),
        ("qwen4exp.ssm.group_count", 2),
        ("qwen4exp.ssm.state_size", 4),
        ("qwen4exp.ssm.conv_kernel", 4),
        ("qwen4exp.ple.layers", 1),
    ];

    impl ModelSource for FakeQ4 {
        fn tensors(&self) -> &[cautreo_formats::TensorInfo] {
            use cautreo_tensor::DType;
            static T: std::sync::OnceLock<Vec<cautreo_formats::TensorInfo>> = std::sync::OnceLock::new();
            T.get_or_init(|| {
                let t = |name: &str, shape: Vec<usize>, len: u64| cautreo_formats::TensorInfo {
                    name: name.into(),
                    dtype: DType::F32,
                    shape,
                    offset: 0,
                    len,
                };
                vec![
                    t("token_embd.weight", vec![100, 8], 100 * 8 * 4),
                    t("output.weight", vec![100, 8], 100 * 8 * 4),
                    t("blk.0.ffn_gate_exps.weight", vec![8, 16, 16], 8 * 16 * 16 * 4),
                    t("blk.0.ffn_gate_shexp.weight", vec![16, 8], 16 * 8 * 4),
                    t("blk.1.attn_q.weight", vec![32, 8], 32 * 8 * 4),
                    t("blk.4.ffn_gate_exps.weight", vec![8, 16, 16], 8 * 16 * 16 * 4),
                    t("per_layer_token_embd.weight", vec![100, 8], 100 * 8 * 4),
                ]
            })
        }
        fn meta(&self, key: &str) -> Option<&cautreo_formats::MetaValue> {
            static M: std::sync::OnceLock<Vec<(String, cautreo_formats::MetaValue)>> = std::sync::OnceLock::new();
            M.get_or_init(|| {
                let mut v: Vec<(String, cautreo_formats::MetaValue)> = FAKE_Q4_META
                    .iter()
                    .map(|(k, x)| (k.to_string(), cautreo_formats::MetaValue::Int(*x)))
                    .collect();
                v.push((
                    "qwen4exp.attention.recurrent_layers".into(),
                    cautreo_formats::MetaValue::Array(vec![
                        cautreo_formats::MetaValue::Bool(true),
                        cautreo_formats::MetaValue::Bool(true),
                        cautreo_formats::MetaValue::Bool(true),
                        cautreo_formats::MetaValue::Bool(false),
                    ]),
                ));
                v
            })
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
        }
        fn tensor_bytes(&self, _info: &cautreo_formats::TensorInfo) -> std::io::Result<&[u8]> {
            Err(std::io::Error::other("fake"))
        }
        fn weights_sha256(&self) -> &str {
            "fake"
        }
    }

    #[test]
    fn qwen4_plan_and_bytes_match_hand_computation() {
        let cfg = ModelConfig {
            arch: cautreo_models::Arch::Other("qwen4exp".into()),
            n_layers: 4,
            d_model: 8,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            ffn_dim: 16,
            vocab: 100,
            max_ctx: 2048,
            rope_theta: 1e4,
            norm_eps: 1e-6,
            tie_embeddings: false,
            qk_norm: true,
            moe: Some(cautreo_models::MoeConfig {
                n_experts: 8,
                top_k: 2,
                expert_ffn_dim: 16,
                n_shared_experts: 0,
                norm_topk_prob: true,
            }),
        };
        let plan = q4_plan(&FakeQ4, cfg.n_layers).unwrap();
        assert_eq!(
            plan.kinds,
            vec![AttnKind::Linear, AttnKind::Linear, AttnKind::Linear, AttnKind::Full]
        );
        let b = q4_bytes_per_token(&FakeQ4, &cfg, &plan, 10);
        // per token: token_embd one row 8*4 + output 100*8*4 + gate_exps 2/8 of 8*16*16*4
        //            + shexp 16*8*4 + attn_q 32*8*4 + PLE (ngram-1)*heads rows = 4 rows of 8*4.
        // blk.4 (MTP) counts 0.
        let want = 8 * 4 + 100 * 8 * 4 + (8 * 16 * 16 * 4) * 2 / 8 + 16 * 8 * 4 + 32 * 8 * 4 + 4 * 8 * 4;
        assert_eq!(b.weights, want as u64);
        // kv: 1 full layer * 2 (K,V) * 1 kv head * 4 dim * 2 bytes (u16) * 10 positions
        //     + 3 linear layers * (2 v heads * 4 d_k * 8 d_v * 4 bytes * 2 r/w).
        assert_eq!(b.kv, 2 * 1 * 4 * 2 * 10 + 3 * (2 * 4 * 8 * 4 * 2) as u64);
    }
}
