//! `cautreo membw` (STREAM-like memory bandwidth) and `cautreo bench` (decode/prefill tok/s
//! against the memory-bandwidth ceiling, plan/01 goal B). Pure std.
use super::{cpu_features, cpu_name, git_commit, model_label, ram_gb, today, Opts};
use cautreo_formats::ModelSource;
use cautreo_models::{AttnKind, DecoderModel, LayerPlan, Model, ModelConfig};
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
    let mut metrics = serde_json::json!({
        "tok_s": m.decode_tok_s,
        "prefill_tok_s": m.prefill_tok_s,
        "ceiling_tok_s": ceiling,
        "mem_bw_gb_s": c.mem_bw_gb_s,
        "ratio_to_ceiling": ratio,
        "bytes_per_token": m.bytes.total(),
        "weight_bytes_per_token": m.bytes.weights,
        "kv_bytes_per_token": m.bytes.kv,
        "ctx_len": m.ctx,
        "prompt_len": m.prompt_len,
        "decode_tokens": m.n_decode,
    });
    if let (Some(rss), Some(map)) = (m.peak_rss_gb, metrics.as_object_mut()) {
        map.insert("peak_rss_gb".into(), rss.into());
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
    let model = super::load_model(Path::new(path), o.threads)?;
    finish(&model, &model_label(Path::new(path)), o, argv)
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
}
