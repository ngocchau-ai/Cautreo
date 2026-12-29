mod bench;
mod parity;
mod ppl;
mod q4hidden;
mod source;

use cautreo_formats::ModelSource;
use cautreo_kernels::parallel::matvec_parallel;
use cautreo_kernels::Backend;
use cautreo_models::testutil::{SynthModel, SynthSpec};
use cautreo_models::DecoderModel;
use cautreo_runtime::{generate, Sampler, SamplerConfig};
use cautreo_tensor::WeightView;
use std::path::Path;

const USAGE: &str = "usage:
  cautreo                       version and backend
  cautreo cpu                   detected CPU features and chosen backend
  cautreo synth [arch] [n]      synthetic random-weight model smoke test
  cautreo run <model.gguf|hf_dir> (--prompt-ids 1,2,3 | --prompt TEXT) [-n N] [--threads T]
  cautreo parity <model.gguf|hf_dir> --vectors <dir> [--positions N] [--out <file>] [--threads T]
  cautreo ppl <model.gguf|hf_dir> --text-file <f> [--tokenizer <hf_dir>] [--ctx 512] [--stride 512]
              [--max-tokens N] [--threads T] [--set NAME] [--out f.json]
  cautreo membw [--threads T] [--mb 1024]
  cautreo chatserve <model.gguf> [--threads T]
                reads requests (n tok tok ...) from stdin, reuses kept states (prompt cache)
  cautreo multi <model.gguf> [--sessions N] [--prompt-len 64] [-n 64] [--threads T]
                [--state-out FILE] [--state-in FILE]
                N concurrent greedy sessions over ONE loaded model (shared weights);
                --state-out writes the post-prefill state of every session (C4ST file) and
                --state-in resumes from such a file instead of prefilling (a file written with
                a different model / CAUTREO_KV1 config is refused)
  cautreo q4hidden <qwen4.gguf> --tokens <trace.bin> --out <prefix> [--threads T]
                qwen4exp: per-row logits + lm-head input hidden state for the 1020 rows of a
                llama.cpp `--save-all-logits` trace (4 chunks x positions 256..510), for R1
  cautreo bench <model.gguf|hf_dir|synth[:arch]> [--threads T] [-n 128] [--prompt-len 32]
                [--out file.json] [--runner-kind cloud|workstation|local-dev]
                [--mem-bw GB/s] [--mb 512]
  any command: --ram-limit 6G   RAM budget for model weights (MoE: hot experts stay, cold ones
                                are paged out); `none` = no limit; env CAUTREO_RAM_LIMIT";

/// Wraps a backend so `matvec` runs row-parallel on `threads` OS threads.
struct Par {
    inner: Box<dyn Backend>,
    threads: usize,
}

impl Backend for Par {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn threads(&self) -> usize {
        self.threads.max(1)
    }
    fn kquant_mode(&self) -> Option<bool> {
        // matmul_parallel splits rows of the same kquant::matmul, so the guarantee carries over
        self.inner.kquant_mode()
    }
    fn matvec(&self, w: &WeightView<'_>, x: &[f32], y: &mut [f32]) {
        matvec_parallel(self.inner.as_ref(), w, x, y, self.threads);
    }
    unsafe fn matmul(&self, w: &WeightView<'_>, xs: &[f32], n: usize, ys: *mut f32, ld: usize) {
        // SAFETY: forwarded contract.
        unsafe {
            cautreo_kernels::parallel::matmul_parallel(
                self.inner.as_ref(),
                w,
                xs,
                n,
                ys,
                ld,
                self.threads,
            )
        }
    }
    unsafe fn matvec_many(&self, jobs: &[cautreo_kernels::MvJob<'_>]) {
        // SAFETY: forwarded contract.
        unsafe { cautreo_kernels::parallel::matvec_many_parallel(self.inner.as_ref(), jobs, self.threads) }
    }
    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        self.inner.rmsnorm(x, weight, eps, out)
    }
    fn softmax(&self, x: &mut [f32]) {
        self.inner.softmax(x)
    }
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        self.inner.silu_mul(gate, up)
    }
    fn rope(&self, head: &mut [f32], pos: usize, theta: f32) {
        self.inner.rope(head, pos, theta)
    }
}

fn backend(threads: usize) -> Box<dyn Backend> {
    let be = cautreo_kernels::detect();
    if threads > 1 {
        Box::new(Par { inner: be, threads })
    } else {
        be
    }
}

/// Detected x86 CPU features relevant to the kernels (empty on other architectures).
fn cpu_features() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut f = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! probe {
            ($($n:tt),*) => { $(if std::is_x86_feature_detected!($n) { f.push($n); })* };
        }
        probe!("sse4.2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl");
    }
    f
}

fn cpu_name() -> String {
    if let Ok(s) = std::env::var("PROCESSOR_IDENTIFIER") {
        return s;
    }
    if let Ok(t) = std::fs::read_to_string("/proc/cpuinfo") {
        if let Some(l) = t.lines().find(|l| l.starts_with("model name")) {
            if let Some((_, v)) = l.split_once(':') {
                return v.trim().to_string();
            }
        }
    }
    std::env::consts::ARCH.to_string()
}

fn ram_gb() -> f64 {
    let Ok(t) = std::fs::read_to_string("/proc/meminfo") else {
        return 0.0;
    };
    t.lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))
        .and_then(|v| v.split_whitespace().next()?.parse::<f64>().ok())
        .map(|kb| (kb / 1024.0 / 1024.0 * 10.0).round() / 10.0)
        .unwrap_or(0.0)
}

fn today() -> String {
    let days = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() / 86400)
        .unwrap_or(0) as i64;
    // Howard Hinnant's civil-from-days.
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

fn git_commit() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

/// Walking skeleton: builds a synthetic random-weight model in-process (scalar F32 path through
/// the `Backend` trait), prefills a prompt and greedily generates token ids.
fn synth_generate(arch: &str, prompt: &[u32], n: usize) -> Result<Vec<u32>, String> {
    let model = DecoderModel::load_with_backend(
        SynthModel::build(&SynthSpec::tiny(arch)),
        Box::new(cautreo_kernels::scalar::Scalar),
    )?;
    let mut sampler = Sampler::new(SamplerConfig::greedy());
    generate(&model, prompt, n, &mut sampler, None)
}

#[derive(Default, Debug, PartialEq)]
struct Opts {
    positional: Vec<String>,
    prompt_ids: Option<Vec<u32>>,
    prompt: Option<String>,
    n: Option<usize>,
    threads: usize,
    threads_set: bool,
    prompt_len: Option<usize>,
    runner_kind: Option<String>,
    mem_bw: Option<f64>,
    mb: Option<usize>,
    vectors: Option<String>,
    positions: Option<usize>,
    out: Option<String>,
    text_file: Option<String>,
    tokenizer: Option<String>,
    ctx: Option<usize>,
    stride: Option<usize>,
    max_tokens: Option<usize>,
    set: Option<String>,
    sessions: Option<usize>,
    tokens: Option<String>,
    /// `--state-out <file>`: write the post-prefill session state (`C4ST` file) and exit path
    state_out: Option<String>,
    /// `--state-in <file>`: resume the sessions from a `C4ST` state file instead of prefilling
    state_in: Option<String>,
}

fn parse_opts(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        threads: 1,
        ..Default::default()
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = |name: &str| -> Result<String, String> {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{name} needs a value"))
        };
        let num = |name: &str, s: String| -> Result<usize, String> {
            s.parse()
                .map_err(|_| format!("{name}: `{s}` is not a number"))
        };
        match a.as_str() {
            "--prompt-ids" => {
                let v = val("--prompt-ids")?;
                let ids = v
                    .split(',')
                    .map(|t| t.trim().parse::<u32>().map_err(|_| format!("bad id `{t}`")))
                    .collect::<Result<Vec<_>, _>>()?;
                o.prompt_ids = Some(ids);
            }
            "--prompt" => o.prompt = Some(val("--prompt")?),
            "-n" => o.n = Some(num("-n", val("-n")?)?),
            "--threads" => {
                o.threads = num("--threads", val("--threads")?)?.max(1);
                o.threads_set = true;
            }
            "--prompt-len" => o.prompt_len = Some(num("--prompt-len", val("--prompt-len")?)?),
            "--runner-kind" => o.runner_kind = Some(val("--runner-kind")?),
            "--mb" => o.mb = Some(num("--mb", val("--mb")?)?.max(1)),
            "--mem-bw" => {
                let v = val("--mem-bw")?;
                let b: f64 = v
                    .parse()
                    .map_err(|_| format!("--mem-bw: `{v}` is not a number"))?;
                if !(b.is_finite() && b > 0.0) {
                    return Err("--mem-bw must be a positive number".into());
                }
                o.mem_bw = Some(b);
            }
            "--vectors" => o.vectors = Some(val("--vectors")?),
            "--positions" => o.positions = Some(num("--positions", val("--positions")?)?),
            "--out" => o.out = Some(val("--out")?),
            "--text-file" => o.text_file = Some(val("--text-file")?),
            "--tokenizer" => o.tokenizer = Some(val("--tokenizer")?),
            "--ctx" => o.ctx = Some(num("--ctx", val("--ctx")?)?),
            "--stride" => o.stride = Some(num("--stride", val("--stride")?)?),
            "--max-tokens" => o.max_tokens = Some(num("--max-tokens", val("--max-tokens")?)?),
            "--set" => o.set = Some(val("--set")?),
            "--sessions" => o.sessions = Some(num("--sessions", val("--sessions")?)?.max(1)),
            "--tokens" => o.tokens = Some(val("--tokens")?),
            "--state-out" => o.state_out = Some(val("--state-out")?),
            "--state-in" => o.state_in = Some(val("--state-in")?),
            "--ram-limit" => {
                let v = val("--ram-limit")?;
                let b = cautreo_models::residency::parse_size(&v)
                    .ok_or_else(|| format!("--ram-limit: `{v}` is not a size (e.g. 6G, 512M, none)"))?;
                cautreo_models::residency::set_ram_limit(b);
            }
            s if s.starts_with('-') => return Err(format!("unknown option `{s}`")),
            _ => o.positional.push(a.clone()),
        }
    }
    Ok(o)
}

fn load_model(path: &Path, threads: usize) -> Result<DecoderModel<source::AnySource>, String> {
    let src = source::open_source(path)?;
    DecoderModel::load_with_backend(src, backend(threads))
}

/// `/proc/self/status` field in kB (Linux only; 0 elsewhere).
fn proc_kb(field: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(field))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse().ok()))
        })
        .unwrap_or(0)
}

/// N concurrent greedy sessions over one loaded model: weights are loaded (mmap) once and
/// shared; each session owns only its KV state. Session `s` uses prompt ids `s+1 ..= s+P`.
/// Prints one JSON line: wall time, aggregate tok/s, VmHWM/RssAnon, and a hash of every
/// session's tokens (so N=1 and N=8 runs can be checked for identical per-session output).
fn cmd_multi(o: &Opts) -> Result<(), String> {
    use cautreo_models::Model;
    use std::time::Instant;
    let path = o.positional.first().ok_or("multi: missing model path")?;
    {
        use cautreo_formats::ModelSource;
        let src = source::open_source(Path::new(path))?;
        if matches!(src.meta("general.architecture"), Some(cautreo_formats::MetaValue::Str(a)) if a == "qwen4exp") {
            return cmd_multi_q4(o, src);
        }
    }
    let model = load_model(Path::new(path), o.threads)?;
    let ns = o.sessions.unwrap_or(1);
    let p = o.prompt_len.unwrap_or(64).max(1);
    let n = o.n.unwrap_or(64).max(1);
    let base_hwm = proc_kb("VmHWM:");
    let base_anon = proc_kb("RssAnon:");
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0usize, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b })
            .0 as u32
    };
    let m = &model;
    let t0 = Instant::now();
    let batched = std::env::var("CAUTREO_MULTI_BATCH").as_deref() == Ok("1");
    let outs: Vec<Result<Vec<u32>, String>> = if batched {
        // One pass per step for ALL sessions (as llama-server's batch): every weight is read
        // once per step, whatever the number of sessions.
        let mut prompts: Vec<Vec<u32>> =
            (0..ns).map(|s| (0..p as u32).map(|i| s as u32 + 1 + i).collect()).collect();
        let mut sts: Vec<_> = (0..ns).map(|_| m.new_state()).collect();
        // CAUTREO_MULTI_FORK=1 (05l A2): one shared prompt is run once, its state is copied to
        // every stream, and stream s continues with its own token 1000 + first + s
        // (CAUTREO_MULTI_FIRST, so one stream can be rerun alone for the equality check).
        if std::env::var("CAUTREO_MULTI_FORK").as_deref() == Ok("1") {
            let first: u32 = std::env::var("CAUTREO_MULTI_FIRST").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            let shared: Vec<u32> = (0..p as u32).map(|i| 1 + i).collect();
            let tp = Instant::now();
            m.forward(&shared, sts[0].as_mut())?;
            let pre = tp.elapsed().as_secs_f64();
            let tf = Instant::now();
            let snap = model.snapshot(sts[0].as_ref())?;
            for st in sts.iter_mut() {
                model.restore(st.as_mut(), &snap)?;
            }
            drop(snap);
            let fork = tf.elapsed().as_secs_f64();
            eprintln!("fork: shared prompt {p} tokens {:.1} ms; copy to {ns} streams {:.2} ms ({:.2} ms/stream); anon after fork {} kB", pre * 1e3, fork * 1e3, fork * 1e3 / ns as f64, proc_kb("RssAnon:"));
            prompts = (0..ns).map(|s| vec![1000 + first + s as u32]).collect();
        }
        let mut run = || -> Result<Vec<Vec<u32>>, String> {
            let mut outs = vec![Vec::with_capacity(n); ns];
            let mut cur: Vec<Vec<u32>> = prompts.clone();
            loop {
                let toks: Vec<&[u32]> = cur.iter().map(|v| &v[..]).collect();
                let lgs = m.forward_multi(&toks, &mut sts)?;
                for (s, lg) in lgs.iter().enumerate() {
                    outs[s].push(argmax(lg));
                }
                if outs[0].len() == n {
                    return Ok(outs);
                }
                cur = outs.iter().map(|o| vec![*o.last().unwrap()]).collect();
            }
        };
        match run() {
            Ok(v) => v.into_iter().map(Ok).collect(),
            Err(e) => return Err(e),
        }
    } else {
        std::thread::scope(|sc| {
        let hs: Vec<_> = (0..ns)
            .map(|s| {
                sc.spawn(move || {
                    let prompt: Vec<u32> = (0..p as u32).map(|i| s as u32 + 1 + i).collect();
                    let mut st = m.new_state();
                    let mut lg = m.forward(&prompt, st.as_mut())?;
                    let mut out = Vec::with_capacity(n);
                    for _ in 0..n {
                        let t = argmax(&lg);
                        out.push(t);
                        if out.len() == n {
                            break;
                        }
                        lg = m.forward(&[t], st.as_mut())?;
                    }
                    Ok(out)
                })
            })
            .collect();
        hs.into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("session panicked".into())))
            .collect()
        })
    };
    let wall = t0.elapsed().as_secs_f64();
    let mut hashes = Vec::with_capacity(ns);
    for r in outs {
        let v = r?;
        let mut h: u64 = 0xcbf29ce484222325;
        for t in &v {
            for b in t.to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x100000001b3);
            }
        }
        hashes.push(format!("\"{h:016x}\""));
    }
    println!(
        "{{\"sessions\":{ns},\"threads\":{},\"prompt_len\":{p},\"n\":{n},\"wall_s\":{wall:.3},\"agg_tok_s\":{:.2},\"hwm_kb\":{},\"anon_kb\":{},\"load_hwm_kb\":{base_hwm},\"load_anon_kb\":{base_anon},\"hashes\":[{}]}}",
        o.threads,
        (ns * n) as f64 / wall,
        proc_kb("VmHWM:"),
        proc_kb("RssAnon:"),
        hashes.join(",")
    );
    Ok(())
}

/// Context length recorded in a `C4ST` state file's JSON metadata (session 0's `len`); `None`
/// for anything that is not a readable C4ST header. Reads only the header (not the body).
fn state_file_len(path: &str) -> Option<usize> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut hdr = [0u8; 12];
    f.read_exact(&mut hdr).ok()?;
    if &hdr[..4] != b"C4ST" {
        return None;
    }
    let mlen = u32::from_le_bytes(hdr[8..12].try_into().ok()?) as usize;
    if mlen > 1 << 20 {
        return None;
    }
    let mut meta = vec![0u8; mlen];
    f.read_exact(&mut meta).ok()?;
    let meta: serde_json::Value = serde_json::from_slice(&meta).ok()?;
    meta["sessions"][0]["len"].as_u64().map(|v| v as usize)
}

/// `multi` for `qwen4exp` (`Qwen4Model`): the B sessions prefill together through
/// `forward_multi` (rows of all sessions batched in one chunk, weights read once per chunk)
/// and then decode together through `forward_multi`, where every dense weight is read once per
/// step for all B tokens. Session `s` uses prompt ids `s+1 ..= s+P`. Prints one JSON line with
/// the wall time of the whole run, the decode-only time and throughput, and a per-session token
/// hash so B=1 vs B>1 (or `CAUTREO_MULTI_SOLO=1`, one session at a time) can be compared for
/// identical output.
fn cmd_multi_q4(o: &Opts, src: source::AnySource) -> Result<(), String> {
    use cautreo_models::Model;
    use std::time::Instant;
    let tl = Instant::now();
    let model = cautreo_models::Qwen4Model::load_with_backend(src, backend(o.threads))?;
    let load_s = tl.elapsed().as_secs_f64();
    let ns = o.sessions.unwrap_or(1);
    let p = o.prompt_len.unwrap_or(64).max(1);
    let n = o.n.unwrap_or(64).max(1);
    let base_hwm = proc_kb("VmHWM:");
    let base_anon = proc_kb("RssAnon:");
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0usize, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b })
            .0 as u32
    };
    let prompts: Vec<Vec<u32>> = match std::env::var("CAUTREO_MULTI_REP").as_deref() {
        Ok("3") => {
            // real prompt ids from CAUTREO_MULTI_PROMPT=<file> (comma/newline separated ids):
            // the first `p` ids for session 0, session s starts `3*s` ids further in (wrapping),
            // so every session sees real text and the sessions differ.
            let path = std::env::var("CAUTREO_MULTI_PROMPT").map_err(|_| "CAUTREO_MULTI_REP=3 needs CAUTREO_MULTI_PROMPT=<file>")?;
            let txt = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
            let ids: Vec<u32> = txt
                .split(|c: char| !c.is_ascii_digit())
                .filter(|w| !w.is_empty())
                .filter_map(|w| w.parse().ok())
                .collect();
            if ids.len() < p {
                return Err(format!("{path}: {} ids, need prompt-len {p}", ids.len()));
            }
            (0..ns).map(|s| (0..p).map(|i| ids[(s * 3 + i) % ids.len()]).collect()).collect()
        }
        Ok("4") => {
            // one real prompt per line of CAUTREO_MULTI_PROMPT=<file> (ids); session s takes line
            // `s % lines`, cut to its last `p` ids (every line needs at least `p`).
            let path = std::env::var("CAUTREO_MULTI_PROMPT").map_err(|_| "CAUTREO_MULTI_REP=4 needs CAUTREO_MULTI_PROMPT=<file>")?;
            let txt = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
            let lines: Vec<Vec<u32>> = txt
                .lines()
                .map(|l| l.split(|c: char| !c.is_ascii_digit()).filter_map(|w| w.parse().ok()).collect::<Vec<u32>>())
                .filter(|v| !v.is_empty())
                .collect();
            if let Some(v) = lines.iter().find(|v| v.len() < p) {
                return Err(format!("{path}: a line has {} ids, need prompt-len {p}", v.len()));
            }
            if lines.is_empty() {
                return Err(format!("{path}: no prompt"));
            }
            (0..ns).map(|s| { let l = &lines[s % lines.len()]; l[l.len() - p..].to_vec() }).collect()
        }
        Ok("1") => {
            // repeated-token prompts (like the `run` n-gram prompt) so n-gram speculation has
            // something to draft from; session s gets its own rotation of the cycle.
            let cyc: [u32; 15] = [16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11, 220];
            (0..ns)
                .map(|s| (0..p).map(|i| cyc[(i + s) % cyc.len()]).collect())
                .collect()
        }
        Ok("2") => {
            // cycle then a break: the model follows the cycle for a while, then diverges, so
            // drafts are partly accepted and the rollback path is exercised.
            let cyc: [u32; 15] = [16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11, 220];
            let cut = (p * 3) / 4;
            (0..ns)
                .map(|s| {
                    (0..p)
                        .map(|i| if i < cut { cyc[(i + s) % cyc.len()] } else { 1 + ((i * 7 + s * 13) % 997) as u32 })
                        .collect()
                })
                .collect()
        }
        _ => (0..ns).map(|s| (0..p as u32).map(|i| s as u32 + 1 + i).collect()).collect(),
    };
    let solo = std::env::var("CAUTREO_MULTI_SOLO").as_deref() == Ok("1");
    let ng = std::env::var("CAUTREO_NGRAM_Q4").ok().filter(|v| v.parse::<usize>().map(|x| x > 0).unwrap_or(v == "1"));
    let t_all = Instant::now();
    if let Some(_ng) = ng {
        if !solo {
            return cmd_multi_q4_ngram(&model, &prompts, ns, p, n, o, base_hwm, base_anon, t_all);
        }
    }
    // `CAUTREO_SPEC=<max drafts>` (with `CAUTREO_MTP=1`, which loads the draft block): the
    // adaptive decoder of `cautreo_models::spec`; `CAUTREO_SPEC_FIXED=1` always drafts the maximum
    if let Some(k) = std::env::var("CAUTREO_SPEC").ok().and_then(|v| v.parse::<usize>().ok()) {
        if !solo {
            return cmd_multi_q4_spec(&model, &prompts, n, k, o, t_all);
        }
    }
    // `CAUTREO_MTP=1` (and the block loaded): MTP (nextn) speculative decoding
    if !solo && std::env::var("CAUTREO_MTP").map(|v| !matches!(v.trim(), "" | "0" | "off" | "false")).unwrap_or(false)
        && model.mtp_cache().is_some()
    {
        return cmd_multi_q4_mtp(&model, &prompts, ns, p, n, o, base_hwm, base_anon, t_all);
    }
    let mut state_b = 0usize;
    let mut state_file_bytes = 0usize;
    let mut resumed = false;
    let mut ctx_len = p;
    let (outs, prefill_s, decode_s): (Vec<Vec<u32>>, f64, f64) = if let Some(sf) = &o.state_in {
        // Resume: load the saved post-prefill state of every session (`--state-in`) instead of
        // prefilling, then decode `-n` tokens exactly as an uninterrupted run would (the stored
        // next-token logits supply the first token).
        let mut sts: Vec<_> = (0..ns).map(|_| model.new_state()).collect();
        let tl = Instant::now();
        let mut lgs = model.load_state_file(&mut sts, Path::new(sf))?;
        state_file_bytes = std::fs::metadata(sf).map(|m| m.len() as usize).unwrap_or(0);
        let load_s = tl.elapsed().as_secs_f64();
        resumed = true;
        ctx_len = state_file_len(sf).unwrap_or(p);
        if lgs.iter().any(|l| l.is_empty()) {
            // no stored logits: run the last token of the saved prompt to get them
            let last: Vec<Vec<u32>> = prompts.iter().map(|q| vec![*q.last().unwrap()]).collect();
            let cur: Vec<&[u32]> = last.iter().map(|v| v.as_slice()).collect();
            lgs = model.forward_multi(&cur, &mut sts)?;
        }
        if let Some(so) = &o.state_out {
            state_file_bytes = model.save_state_file(&sts, &lgs, Path::new(so))?;
            eprintln!("state: wrote {} sessions to {so} ({state_file_bytes} bytes) after load", sts.len());
        }
        let td = Instant::now();
        let mut outs: Vec<Vec<u32>> = (0..ns).map(|_| Vec::with_capacity(n)).collect();
        for _ in 0..n {
            for s in 0..ns {
                outs[s].push(argmax(&lgs[s]));
            }
            let cur: Vec<&[u32]> = outs.iter().map(|o| std::slice::from_ref(o.last().unwrap())).collect();
            lgs = model.forward_multi(&cur, &mut sts)?;
        }
        state_b = sts.iter().map(|st| model.state_bytes(st.as_ref())).sum();
        eprintln!("state_in: {sf} ({state_file_bytes} bytes), load {:.3} s, sessions {ns}, ctx len {ctx_len}", load_s);
        (outs, load_s, td.elapsed().as_secs_f64())
    } else if solo {
        // Reference path: every session alone, sequentially (same code `run` uses).
        let mut outs = Vec::with_capacity(ns);
        let (mut pf, mut dc) = (0f64, 0f64);
        for (s, prompt) in prompts.iter().enumerate() {
            let tp = Instant::now();
            let mut st = model.new_state();
            let mut lg = model.forward(prompt, st.as_mut())?;
            pf += tp.elapsed().as_secs_f64();
            if let Some(so) = &o.state_out {
                let f = if ns == 1 { so.clone() } else { format!("{so}.{s}") };
                let r: Vec<Box<dyn cautreo_models::State>> = vec![st];
                state_file_bytes = model.save_state_file(&r, &[lg.clone()], Path::new(&f))?;
                st = r.into_iter().next().unwrap();
                eprintln!("state: wrote session {s} ({}, {state_file_bytes} bytes) to {f}", prompt.len());
            }
            let mut out = Vec::with_capacity(n);
            let td = Instant::now();
            for _ in 0..n {
                out.push(argmax(&lg));
                lg = model.forward(&[out[out.len() - 1]], st.as_mut())?;
            }
            dc += td.elapsed().as_secs_f64();
            state_b += model.state_bytes(st.as_ref());
            let _ = s;
            outs.push(out);
        }
        (outs, pf, dc)
    } else {
        let mut sts: Vec<_> = (0..ns).map(|_| model.new_state()).collect();
        let tp = Instant::now();
        let cur: Vec<&[u32]> = prompts.iter().map(|p| p.as_slice()).collect();
        let mut lgs: Vec<Vec<f32>> = model.forward_multi(&cur, &mut sts)?;
        let prefill_s = tp.elapsed().as_secs_f64();
        if let Some(so) = &o.state_out {
            state_file_bytes = model.save_state_file(&sts, &lgs, Path::new(so))?;
            let lens: Vec<usize> = prompts.iter().map(|q| q.len()).collect();
            eprintln!("state: wrote {} session(s) {lens:?} to {so} ({state_file_bytes} bytes)", sts.len());
        }
        if cautreo_models::prof::on() || cautreo_models::prof::on2() {
            eprintln!("prof_prefill {}", cautreo_models::prof::report());
            eprintln!("prof2_prefill {}", cautreo_models::prof::report2());
            cautreo_models::prof::reset();
            cautreo_models::prof::reset2();
        }
        let td = Instant::now();
        let mut outs: Vec<Vec<u32>> = (0..ns).map(|_| Vec::with_capacity(n)).collect();
        for _ in 0..n {
            for s in 0..ns {
                outs[s].push(argmax(&lgs[s]));
            }
            let cur: Vec<&[u32]> = outs.iter().map(|o| std::slice::from_ref(o.last().unwrap())).collect();
            lgs = model.forward_multi(&cur, &mut sts)?;
        }
        state_b = sts.iter().map(|st| model.state_bytes(st.as_ref())).sum();
        (outs, prefill_s, td.elapsed().as_secs_f64())
    };
    let wall = t_all.elapsed().as_secs_f64();
    if std::env::var_os("CAUTREO_DUMP_TOKENS").is_some() {
        eprintln!("base_tokens {outs:?}");
    }
    if cautreo_models::prof::on() || cautreo_models::prof::on2() {
        eprintln!("prof {}", cautreo_models::prof::report());
        eprintln!("prof2 {}", cautreo_models::prof::report2());
    }
    if cautreo_models::moe::stats::on() {
        eprintln!("moestat {}", cautreo_models::moe::stats::report());
    }
    let mut hashes = Vec::with_capacity(ns);
    for v in &outs {
        let mut h: u64 = 0xcbf29ce484222325;
        for t in v {
            for b in t.to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x100000001b3);
            }
        }
        hashes.push(format!("\"{h:016x}\""));
    }
    println!(
        "{{\"sessions\":{ns},\"threads\":{},\"prompt_len\":{p},\"ctx_len\":{ctx_len},\"n\":{n},\"load_s\":{load_s:.3},\"wall_s\":{wall:.3},\"prefill_s\":{prefill_s:.3},\"decode_s\":{decode_s:.3},\"agg_tok_s\":{:.2},\"decode_tok_s\":{:.2},\"solo\":{solo},\"hwm_kb\":{},\"anon_kb\":{},\"load_hwm_kb\":{base_hwm},\"load_anon_kb\":{base_anon},\"state_bytes\":{state_b},\"state_file_bytes\":{state_file_bytes},\"resumed\":{resumed},\"hashes\":[{}]}}",
        o.threads,
        (ns * n) as f64 / wall,
        (ns * n) as f64 / decode_s.max(1e-9),
        proc_kb("VmHWM:"),
        proc_kb("RssAnon:"),
        hashes.join(",")
    );
    Ok(())
}

/// Greedy decoding of every prompt with `cautreo_models::spec::SpecDecoder`.
fn cmd_multi_q4_spec(
    model: &cautreo_models::Qwen4Model<source::AnySource>,
    prompts: &[Vec<u32>],
    n: usize,
    k: usize,
    o: &Opts,
    t_all: std::time::Instant,
) -> Result<(), String> {
    use cautreo_models::spec::{SpecConfig, SpecDecoder, SpecSession};
    use std::time::Instant;
    let ns = prompts.len();
    let cfg = SpecConfig { max_draft: k, fixed: std::env::var("CAUTREO_SPEC_FIXED").as_deref() == Ok("1") };
    let mut dec = SpecDecoder::new(model, cfg);
    let mut argmax = |_: usize, v: &[f32]| v.iter().enumerate().fold((0usize, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0 as u32;
    let ps: Vec<&[u32]> = prompts.iter().map(|p| p.as_slice()).collect();
    let tp = Instant::now();
    let mut ss = dec.start(&ps, &mut argmax)?;
    let prefill_s = tp.elapsed().as_secs_f64();
    if cautreo_models::prof::on() {
        cautreo_models::prof::reset();
    }
    let td = Instant::now();
    let mut outs: Vec<Vec<u32>> = ss.iter().map(|s| vec![s.last_token()]).collect();
    while outs.iter().any(|v| v.len() < n) {
        let act: Vec<usize> = (0..ns).filter(|&s| outs[s].len() < n).collect();
        let room: Vec<usize> = act.iter().map(|&s| n - outs[s].len()).collect();
        let mut r: Vec<&mut SpecSession> = ss.iter_mut().enumerate().filter(|(s, _)| act.contains(s)).map(|(_, s)| s).collect();
        for (i, got) in dec.step(&mut r, &room, &mut argmax)?.into_iter().enumerate() {
            outs[act[i]].extend(got);
        }
    }
    let decode_s = td.elapsed().as_secs_f64();
    if std::env::var_os("CAUTREO_DUMP_TOKENS").is_some() {
        eprintln!("spec_tokens {outs:?}");
    }
    if cautreo_models::prof::on() {
        eprintln!("prof {}", cautreo_models::prof::report());
    }
    let s = dec.stats;
    let c = dec.cost();
    eprintln!("spec_timing draft_s={:.3} verify_s={:.3} commit_s={:.3} row_ms={:.1} draft_ms={:.1}", s.draft_s, s.verify_s, s.commit_s, c.per_row() * 1e3, c.per_draft() * 1e3);
    let hashes: Vec<String> = outs
        .iter()
        .map(|v| {
            let h = v[..n].iter().flat_map(|t| t.to_le_bytes()).fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
            format!("\"{h:016x}\"")
        })
        .collect();
    println!(
        "{{\"sessions\":{ns},\"threads\":{},\"prompt_len\":{},\"n\":{n},\"spec\":{k},\"wall_s\":{:.3},\"prefill_s\":{prefill_s:.3},\"decode_s\":{decode_s:.3},\"decode_tok_s\":{:.2},\"passes\":{},\"rows\":{},\"drafted\":{},\"accepted\":{},\"hwm_kb\":{},\"anon_kb\":{},\"hashes\":[{}]}}",
        o.threads,
        prompts[0].len(),
        t_all.elapsed().as_secs_f64(),
        (ns * n) as f64 / decode_s.max(1e-9),
        s.passes,
        s.rows,
        s.drafted,
        s.accepted,
        proc_kb("VmHWM:"),
        proc_kb("RssAnon:"),
        hashes.join(",")
    );
    Ok(())
}

/// MTP (nextn) speculative decoding for `multi` on Qwen4 (`CAUTREO_MTP=1`): every session keeps
/// its trunk state, its own [`cautreo_models::MtpCache`] (the draft block's KV / indexer cache) and
/// the last trunk residual. Per pass: the draft block proposes up to `CAUTREO_MTP_K` tokens
/// (default 1) chained from the trunk residual of the previous position; the whole batch of
/// `[pending, tok, drafts]` is verified in ONE `forward_multi_logits_res` pass (rows of all
/// sessions batched, dense weights read once); the matching draft prefix is accepted, the trunk is
/// rolled back (`Qwen4Model::rollback`) and the accepted tokens are replayed at the front of the
/// next pass on a mismatch, and the draft cache is rolled back and re-fed with the trunk's true
/// residuals so its KV never keeps a chained-draft row. Greedy output therefore equals plain
/// `multi` bit for bit. Env: `CAUTREO_MTP_K` (max drafts per pass, default 1).
fn cmd_multi_q4_mtp(
    model: &cautreo_models::Qwen4Model<source::AnySource>,
    prompts: &[Vec<u32>],
    ns: usize,
    p: usize,
    n: usize,
    o: &Opts,
    base_hwm: u64,
    base_anon: u64,
    t_all: std::time::Instant,
) -> Result<(), String> {
    use cautreo_models::Model;
    use std::time::Instant;
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    // `CAUTREO_MTP_NGRAM=1`: the draft block and an n-gram (history lookup) share the pass.
    // Slot 1 of a session's drafts is always the MTP block's token (as with plain MTP); slots
    // 2.. come from the session's own token history through `NgramIndex` when it has a match,
    // and from the chained MTP block otherwise (same as `CAUTREO_MTP_K > 1`). `CAUTREO_MTP_K`
    // defaults to 3 in that mode; `CAUTREO_NGRAM_N` (4) / `CAUTREO_NGRAM_MIN` (3 in this
    // mode) size the index, and the chained fallback only runs on a history that repeats.
    let ngram_on = std::env::var("CAUTREO_MTP_NGRAM")
        .map(|v| !matches!(v.trim(), "" | "0" | "off" | "false"))
        .unwrap_or(false);
    // measured on the repeating prompt (s1, 5 interleaved reps): K=2 median 12.63, K=3 13.05,
    // K=4 11.65, baseline (K=1) 11.58 tok/s; at s2 K=2/K=3 tie (15.77 / 15.69). K=3 is the
    // default in this mode, `CAUTREO_MTP_K` still overrides it.
    let kmax = env("CAUTREO_MTP_K", if ngram_on { 3 } else { 1 }).max(1);
    let n_max = env("CAUTREO_NGRAM_N", 4).max(1);
    // min suffix 3 in this mode: a 2-gram hit on ordinary text is mostly a repeated token pair
    // that drafts a wrong token, costing a verify row (measured: prompt (a) 17 passes / 37 rows
    // with MIN=2 vs 17 / 37 identical-to-baseline at MIN=3, while the repeating prompt (b) keeps
    // its 12 passes / tpp 2.83 at both).
    let n_min = env("CAUTREO_NGRAM_MIN", 3).clamp(1, n_max);
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0usize, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b })
            .0 as u32
    };
    let mut sts: Vec<_> = (0..ns).map(|_| model.new_state()).collect();
    let mut mcs: Vec<_> = (0..ns).map(|_| model.mtp_cache().expect("mtp cache")).collect();
    // marks: `mm2` right after the first draft row of a pass (len == llen + 1)
    let mut mm2: Vec<cautreo_models::MtpMark> = (0..ns).map(|_| Default::default()).collect();
    let mut tmk: Vec<cautreo_models::Q4Mark> = (0..ns).map(|_| Default::default()).collect();
    // prefill: trunk residuals of every prompt position and the logits of the last one
    let tp = Instant::now();
    let cur: Vec<&[u32]> = prompts.iter().map(|q| q.as_slice()).collect();
    let skips = vec![p - 1; ns];
    let (plgs, pres) = {
        let (l, rr) = {
            let mut all: Vec<Box<dyn cautreo_models::State>> = std::mem::take(&mut sts);
            let mut asts: Vec<&mut dyn cautreo_models::State> = Vec::with_capacity(ns);
            for st in all.iter_mut() {
                asts.push(st.as_mut());
            }
            let r = model.forward_multi_logits_res(&cur, &mut asts, &skips);
            drop(asts);
            sts = all;
            r?
        };
        (l, rr)
    };
    let prefill_s = tp.elapsed().as_secs_f64();
    if cautreo_kernels::mprof::on() {
        eprintln!("mprof_prefill {}", cautreo_kernels::mprof::report());
        cautreo_kernels::mprof::reset();
    }
    if cautreo_models::prof::on() || cautreo_models::prof::on2() {
        eprintln!("prof_prefill {}", cautreo_models::prof::report());
        eprintln!("prof2_prefill {}", cautreo_models::prof::report2());
        cautreo_models::prof::reset();
        cautreo_models::prof::reset2();
    }
    let td = Instant::now();
    let mut outs: Vec<Vec<u32>> = (0..ns).map(|_| Vec::with_capacity(n)).collect();
    let mut tok: Vec<u32> = (0..ns).map(|s| argmax(&plgs[s][0])).collect();
    let mut prev_h: Vec<Vec<f32>> = (0..ns).map(|s| pres[s][p - 1].clone()).collect();
    let mut llen: Vec<usize> = vec![p; ns];
    // prime the draft caches: position q takes (t_q, h_{q-1}), with a zero hidden at q = 0.
    // One batched `mtp_step_rows` call for every session's whole prompt (rows session-major, so
    // each session's rows are its own consecutive history).
    {
        let zeros: Vec<Vec<f32>> = (0..ns).map(|s| vec![0f32; prev_h[s].len()]).collect();
        let mut sess_v = Vec::with_capacity(ns * p);
        let mut toks_v = Vec::with_capacity(ns * p);
        let mut hids: Vec<Vec<f32>> = Vec::with_capacity(ns * p);
        let mut poss_v = Vec::with_capacity(ns * p);
        let want_v = vec![false; ns * p];
        for s in 0..ns {
            for q in 0..p {
                sess_v.push(s);
                toks_v.push(prompts[s][q]);
                hids.push(if q == 0 { zeros[s].clone() } else { pres[s][q - 1].clone() });
                poss_v.push(q);
            }
        }
        let hr: Vec<&[f32]> = hids.iter().map(|h| h.as_slice()).collect();
        let mut mr: Vec<&mut cautreo_models::MtpCache> = mcs.iter_mut().collect();
        model.mtp_step_rows(&mut mr, &sess_v, &toks_v, &hr, &poss_v, &want_v)?;
        drop(mr);
    }
    // `CAUTREO_MTP_BATCH=0`: per-session sequential drafting (the old path, for A/B checks)
    let batch_draft = std::env::var("CAUTREO_MTP_BATCH").as_deref() != Ok("0");
    let mut pending: Vec<Vec<u32>> = (0..ns).map(|_| Vec::new()).collect();
    let mut drafts: Vec<Vec<u32>> = (0..ns).map(|_| Vec::new()).collect();
    let mut feed: Vec<Vec<u32>> = (0..ns).map(|_| Vec::new()).collect();
    // draft-block rows that re-feed the accepted drafts with the verify pass's true residuals,
    // carried to the front of the next pass's draft call (one batched call per pass)
    let mut rf: Vec<Vec<(u32, Vec<f32>, usize)>> = vec![Vec::new(); ns];
    let (mut passes, mut drafted, mut accepted) = (0usize, 0usize, 0usize);
    let (mut drafted_ng, mut accepted_ng) = (0usize, 0usize);
    let (mut t_draft, mut t_ver, mut n_draft, mut n_refeed, mut rows_tot) = (0f64, 0f64, 0usize, 0usize, 0usize);
    for s in 0..ns {
        outs[s].push(tok[s]);
    }
    // `CAUTREO_MTP_NGRAM=1`: per-session n-gram index over the session's own history (prompt +
    // generated tokens, last one == `tok[s]`); drafts slots 2.. of a pass when it has a match.
    let mut hist: Vec<Vec<u32>> = (0..ns).map(|s| prompts[s].clone()).collect();
    let mut idx: Vec<NgramIndex> = (0..ns).map(|_| NgramIndex::new(n_min, n_max)).collect();
    let mut ngd: Vec<Vec<u32>> = (0..ns).map(|_| Vec::new()).collect();
    // ngs: n-gram tokens the index predicted; ngn: of those, how many sit in `drafts[s]` slots 1..
    let mut ngs: Vec<usize> = vec![0; ns];
    let mut ngn: Vec<usize> = vec![0; ns];
    let (mut drafted_chain, mut accepted_chain) = (0usize, 0usize);
    // Draft-source arbitration. Slot 1 of a pass is always the MTP block's token. Slots 2..
    // are the n-gram index's tokens when it has a match, otherwise the chained MTP block's.
    // Each source is scored on its recent token-level acceptance (last `seen_max` passes that
    // drafted with it); a source below `CAUTREO_MTP_NGRAM_MINACC` (default 0.5, 0 = never
    // gate) is benched for `CAUTREO_MTP_NGRAM_COOL` passes (default 32) and then probed once.
    // When both have a score, the one with the higher rate wins (n-gram on a tie). It only
    // decides how many tokens are drafted, never which tokens are emitted, so the greedy
    // output equals plain MTP bit for bit.
    let minacc: f64 = std::env::var("CAUTREO_MTP_NGRAM_MINACC")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.5);
    let cool_len = env("CAUTREO_MTP_NGRAM_COOL", 32).max(1);
    let mut ng_seen: Vec<Vec<(u32, u32)>> = (0..ns).map(|_| Vec::new()).collect();
    let mut ng_cool: Vec<usize> = vec![0; ns];
    let mut ch_seen: Vec<Vec<(u32, u32)>> = (0..ns).map(|_| Vec::new()).collect();
    let mut ch_cool: Vec<usize> = vec![0; ns];
    // `rep`: this session's history repeats (the n-gram index matched in the last `rep_ttl`
    // passes). Only then is the chained MTP block asked for slots 2.. when the n-gram has no
    // match, so a non-repeating prompt keeps plain MTP K=1, i.e. exactly the baseline.
    let rep_ttl = env("CAUTREO_MTP_NGRAM_REPTTL", 8).max(1);
    let mut rep: Vec<usize> = vec![0; ns];
    let mut probes = 0usize;
    // recent token-level acceptance of a draft source: (accepted, drafted) pairs
    let rate = |v: &Vec<(u32, u32)>| -> Option<f64> {
        let tot: u32 = v.iter().map(|x| x.1).sum();
        if tot == 0 {
            return None;
        }
        Some(v.iter().map(|x| x.0).sum::<u32>() as f64 / tot as f64)
    };
    while outs.iter().any(|v| v.len() < n) {
        let mut ks: Vec<usize> = vec![0; ns];
        for s in 0..ns {
            drafts[s].clear();
            ngd[s].clear();
            ngs[s] = 0;
            ngn[s] = 0;
            if outs[s].len() >= n {
                continue;
            }
            let room = n - outs[s].len();
            if room < 2 {
                continue;
            }
            let cap = kmax.min(room - 1);
            if ngram_on {
                // history = prompt + everything generated so far; its last token is `tok[s]`
                hist[s].clear();
                hist[s].extend_from_slice(&prompts[s]);
                hist[s].extend_from_slice(&outs[s]);
                idx[s].update(&hist[s]);
                // no extra rows on top of a backlog of unverified tokens: every rejected draft
                // replays the pending prefix, so a growing `pending` would make the verify pass
                // quadratic. A pass with slot 1 only always drains it.
                let roomy = cap > 1 && pending[s].len() <= 1;
                // n-gram drafts: only while their recent acceptance holds
                let mut ng_ok = roomy;
                if ng_cool[s] > 0 {
                    ng_cool[s] -= 1;
                    if ng_cool[s] > 0 {
                        ng_ok = false;
                    } else {
                        probes += 1;
                        ng_seen[s].clear();
                    }
                } else if ng_seen[s].len() >= 1 && rate(&ng_seen[s]).unwrap_or(0.0) < minacc {
                    ng_ok = false;
                    ng_cool[s] = cool_len;
                    ng_seen[s].clear();
                }
                // the match itself is the repetition signal: it is read before the gate so
                // benching the n-gram does not hide that this history repeats
                if roomy {
                    idx[s].draft(&hist[s], cap - 1, &mut ngd[s]);
                }
                if !ngd[s].is_empty() {
                    rep[s] = rep_ttl;
                }
                if !ng_ok {
                    ngd[s].clear();
                }
                ngs[s] = ngd[s].len().min(cap - 1);
                if rep[s] > 0 {
                    rep[s] -= 1;
                }
                // the better recent source wins; a source that keeps losing is not asked again
                // until its bench expires
                let ng_rate = rate(&ng_seen[s]);
                let ch_rate = rate(&ch_seen[s]);
                let use_ng = match (ng_rate, ch_rate) {
                    (Some(a), Some(b)) => a + 0.05 >= b,
                    _ => true,
                };
                // chained MTP: asked for slots 2.. on a history that repeats and when the
                // n-gram is not the chosen source (or has no match)
                let mut ch_ok = roomy && rep[s] > 0 && !(use_ng && ngs[s] > 0);
                if ch_cool[s] > 0 {
                    ch_cool[s] -= 1;
                    if ch_cool[s] > 0 {
                        ch_ok = false;
                    } else {
                        probes += 1;
                        ch_seen[s].clear();
                    }
                } else if ch_seen[s].len() >= 2 && rate(&ch_seen[s]).unwrap_or(0.0) < minacc {
                    ch_ok = false;
                    ch_cool[s] = cool_len;
                    ch_seen[s].clear();
                }
                if !use_ng {
                    ngs[s] = 0;
                }
                ks[s] = if ngs[s] > 0 {
                    1 + ngs[s]
                } else if ch_ok {
                    cap
                } else {
                    1
                };
            } else {
                ks[s] = cap;
            }
        }
        for s in 0..ns {
            if ks[s] > 0 {
                model.mark(sts[s].as_ref(), &mut tmk[s])?;
            }
        }
        // ONE batched draft call: each session's pending refeed rows (want=false) followed by its
        // first draft row for this pass (want=true). Rows are session-major (ascending session,
        // each session's rows consecutive), which is the order `mtp_step_rows` expects.
        let mut ctok: Vec<u32> = tok.clone();
        let mut chid: Vec<Vec<f32>> = prev_h.clone();
        {
            let mut sess_v: Vec<usize> = Vec::new();
            let mut toks_v: Vec<u32> = Vec::new();
            let mut hids: Vec<Vec<f32>> = Vec::new();
            let mut poss_v: Vec<usize> = Vec::new();
            let mut want_v: Vec<bool> = Vec::new();
            for s in 0..ns {
                for (t, h, p0) in rf[s].drain(..) {
                    sess_v.push(s);
                    toks_v.push(t);
                    hids.push(h);
                    poss_v.push(p0);
                    want_v.push(false);
                    n_refeed += 1;
                }
                if ks[s] > 0 {
                    sess_v.push(s);
                    toks_v.push(tok[s]);
                    hids.push(prev_h[s].clone());
                    poss_v.push(llen[s]);
                    want_v.push(true);
                }
            }
            if !sess_v.is_empty() {
                let _td = Instant::now();
                let hr: Vec<&[f32]> = hids.iter().map(|h| h.as_slice()).collect();
                let mut mr: Vec<&mut cautreo_models::MtpCache> = mcs.iter_mut().collect();
                let (lgs, res) = model.mtp_step_rows(&mut mr, &sess_v, &toks_v, &hr, &poss_v, &want_v)?;
                drop(mr);
                t_draft += _td.elapsed().as_secs_f64();
                for (k, &s) in sess_v.iter().enumerate() {
                    if !want_v[k] {
                        continue;
                    }
                    n_draft += 1;
                    let d = argmax(&lgs[k]);
                    drafts[s].push(d);
                    ctok[s] = d;
                    chid[s] = res[k].clone();
                    // the draft cache now holds this session's `llen + 1` rows
                    mcs[s].mark(&mut mm2[s]);
                }
            }
        }
        // `CAUTREO_MTP_NGRAM=1`: slots 2.. take the n-gram draft when the session has a match
        // (slot 1 above is the MTP block's token). A session with no n-gram match keeps the
        // chained-MTP fallback (`ks[s] == kmax`), exactly as `CAUTREO_MTP_K > 1`.
        if ngram_on {
            for s in 0..ns {
                if ngs[s] > 0 {
                    let take = ngs[s].min(ks[s].saturating_sub(1)).min(kmax.saturating_sub(1));
                    for &t in &ngd[s][..take] {
                        drafts[s].push(t);
                    }
                    ngn[s] = take;
                }
            }
        }
        // chained drafts 2..k (K=1 never enters this loop; each round is one batched call)
        for i in 1..kmax {
            // sessions that still need slot `i` (the n-gram filled fewer than `ks - 1` of them)
            let act: Vec<usize> = (0..ns)
                .filter(|&s| ks[s] > i && drafts[s].len() <= i && !(ngram_on && ngn[s] > 0))
                .collect();
            if act.is_empty() {
                break;
            }
            let tk: Vec<u32> = act.iter().map(|&s| ctok[s]).collect();
            let hr: Vec<&[f32]> = act.iter().map(|&s| chid[s].as_slice()).collect();
            let ps: Vec<usize> = act.iter().map(|&s| llen[s] + i).collect();
            let want_v = vec![true; act.len()];
            let _td = Instant::now();
            let mut mr: Vec<&mut cautreo_models::MtpCache> = mcs.iter_mut().collect();
            let (lgs, res) = model.mtp_step_rows(&mut mr, &act, &tk, &hr, &ps, &want_v)?;
            drop(mr);
            t_draft += _td.elapsed().as_secs_f64();
            n_draft += act.len();
            for (k, &s) in act.iter().enumerate() {
                let d = argmax(&lgs[k]);
                drafts[s].push(d);
                ctok[s] = d;
                chid[s] = res[k].clone();
            }
        }
        for s in 0..ns {
            if outs[s].len() >= n {
                continue;
            }
            feed[s].clear();
            feed[s].extend_from_slice(&pending[s]);
            feed[s].push(tok[s]);
            feed[s].extend_from_slice(&drafts[s]);
        }
        let active: Vec<usize> = (0..ns).filter(|&s| outs[s].len() < n).collect();
        let skips: Vec<usize> = active.iter().map(|&s| pending[s].len()).collect();
        let toks: Vec<&[u32]> = active.iter().map(|&s| feed[s].as_slice()).collect();
        let mut all: Vec<Box<dyn cautreo_models::State>> = std::mem::take(&mut sts);
        let mut asts: Vec<&mut dyn cautreo_models::State> = Vec::with_capacity(active.len());
        for (s, st) in all.iter_mut().enumerate() {
            if active.contains(&s) {
                asts.push(st.as_mut());
            }
        }
        rows_tot += toks.iter().map(|t| t.len()).sum::<usize>();
        let _tv = Instant::now();
        let pr = model.forward_multi_logits_res(&toks, &mut asts, &skips);
        t_ver += _tv.elapsed().as_secs_f64();
        drop(asts);
        sts = all;
        let (lgs, hrows) = pr?;
        passes += 1;
        let mut prev_next: Vec<Option<Vec<f32>>> = vec![None; ns];
        for (i, &s) in active.iter().enumerate() {
            let d = drafts[s].len();
            let m = pending[s].len();
            let preds: Vec<u32> = lgs[i].iter().map(|l| argmax(l)).collect();
            let mut j = 0usize;
            while j < d && j < preds.len() && drafts[s][j] == preds[j] {
                j += 1;
            }
            drafted += d;
            accepted += j;
            if ngram_on {
                // slot 0 is the MTP token, slots 1..=ngn the n-gram drafts, the rest chained MTP
                let extra = d.saturating_sub(1);
                let extra_ok = j.saturating_sub(1).min(extra);
                let ngn_here = ngn[s].min(extra);
                drafted_ng += ngn_here;
                accepted_ng += extra_ok.min(ngn_here);
                drafted_chain += extra - ngn_here;
                accepted_chain += extra_ok.saturating_sub(ngn_here);
                if ngn_here > 0 {
                    ng_seen[s].push((extra_ok.min(ngn_here) as u32, ngn_here as u32));
                    if ng_seen[s].len() > 2 {
                        ng_seen[s].remove(0);
                    }
                }
                if extra > ngn_here {
                    ch_seen[s].push((extra_ok.saturating_sub(ngn_here) as u32, (extra - ngn_here) as u32));
                    if ch_seen[s].len() > 2 {
                        ch_seen[s].remove(0);
                    }
                }

            }
            let next = preds[j];
            let lold = llen[s];
            // trunk state: on a miss drop the rejected rows and replay the accepted prefix
            if j < d {
                model.rollback(sts[s].as_mut(), &tmk[s])?;
                pending[s].clear();
                pending[s].extend_from_slice(&feed[s][..m + 1 + j]);
            } else {
                pending[s].clear();
            }
            // the draft block's KV: drop the chained draft rows (they used the draft's own
            // residual as `h_nextn`, not the trunk's) and re-feed the accepted drafts with the
            // verify pass's true residuals. The row of `tok` (the first draft step) is kept.
            if d > 0 {
                mcs[s].rollback(&mm2[s])?;
                for r in 1..=j {
                    // draft r sits at trunk position lold + r, paired with h_{lold + r - 1}
                    rf[s].push((drafts[s][r - 1], hrows[i][m + r - 1].clone(), lold + r));
                }
            }
            prev_next[s] = Some(hrows[i][m + j].clone());
            for &t in &drafts[s][..j] {
                if outs[s].len() < n {
                    outs[s].push(t);
                }
            }
            if outs[s].len() < n {
                outs[s].push(next);
            }
            tok[s] = next;
            llen[s] = lold + 1 + j;
        }
        for s in 0..ns {
            if let Some(h) = prev_next[s].take() {
                prev_h[s] = h;
            }
        }
    }
    let decode_s = td.elapsed().as_secs_f64();
    let wall = t_all.elapsed().as_secs_f64();
    let state_b: usize = sts.iter().map(|s| model.state_bytes(s.as_ref())).sum();
    let mtp_b: usize = mcs.iter().map(|c| c.bytes()).sum();
    let (pp_f16, pp_kv1) = model.mtp_cache_bytes_per_pos().unwrap_or((0, 0));
    let mut hashes = Vec::with_capacity(ns);
    for v in &outs {
        let mut h: u64 = 0xcbf29ce484222325;
        for t in v {
            for b in t.to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x100000001b3);
            }
        }
        hashes.push(format!("\"{h:016x}\""));
    }
    if std::env::var_os("CAUTREO_MTP_TIMING").is_some() {
        eprintln!("mtp_timing draft_s={t_draft:.3} n_draft={n_draft} n_refeed={n_refeed} verify_s={t_ver:.3} passes={passes} rows={rows_tot}");
    }
    if cautreo_kernels::mprof::on() {
        eprintln!("{}", cautreo_kernels::mprof::report());
    }
    if cautreo_models::prof::on() || cautreo_models::prof::on2() {
        eprintln!("prof {}", cautreo_models::prof::report());
        eprintln!("prof2 {}", cautreo_models::prof::report2());
    }
    let acc_pct = if drafted == 0 { 0.0 } else { 100.0 * accepted as f64 / drafted as f64 };
    let acc_ng_pct = if drafted_ng == 0 { 0.0 } else { 100.0 * accepted_ng as f64 / drafted_ng as f64 };
    let tpp_val = if passes == 0 { 0.0 } else { rows_tot as f64 / passes as f64 };
    if std::env::var_os("CAUTREO_DUMP_TOKENS").is_some() {
        eprintln!("mtp_tokens {outs:?}");
    }
    println!(
        "{{\"sessions\":{ns},\"threads\":{},\"prompt_len\":{p},\"n\":{n},\"wall_s\":{wall:.3},\"prefill_s\":{prefill_s:.3},\"decode_s\":{decode_s:.3},\"agg_tok_s\":{:.2},\"decode_tok_s\":{:.2},\"solo\":false,\"mtp\":true,\"ngram\":{},\"kmax\":{kmax},\"batched\":{batch_draft},\"passes\":{passes},\"rows\":{rows_tot},\"tpp\":{tpp_val:.3},\"drafted\":{drafted},\"accepted\":{accepted},\"accept_rate_pct\":{acc_pct:.2},\"drafted_ngram\":{drafted_ng},\"accepted_ngram\":{accepted_ng},\"accept_rate_ngram_pct\":{acc_ng_pct:.2},\"drafted_chain\":{drafted_chain},\"accepted_chain\":{accepted_chain},\"probes\":{probes},\"hwm_kb\":{},\"anon_kb\":{},\"load_hwm_kb\":{base_hwm},\"load_anon_kb\":{base_anon},\"state_bytes\":{state_b},\"mtp_cache_bytes\":{mtp_b},\"mtp_cache_pos_f16\":{pp_f16},\"mtp_cache_pos_kv1\":{pp_kv1},\"hashes\":[{}]}}",
        o.threads,
        (ns * n) as f64 / wall,
        (ns * n) as f64 / decode_s.max(1e-9),
        if ngram_on { "true" } else { "false" },
        proc_kb("VmHWM:"),
        proc_kb("RssAnon:"),
        hashes.join(",")
    );
    Ok(())
}

/// N-gram speculative decoding for `multi` on Qwen4 (`CAUTREO_NGRAM_Q4=1`): every session keeps
/// its own token history and its own `NgramIndex`, drafts up to `k` tokens from the longest suffix
/// of its own history, and the whole batch is verified in ONE `forward_multi_logits` pass (all
/// sessions fed their pending + accepted + draft tokens together, so the dense weights are read
/// once per chunk for the whole batch). The matching prefix of each session's draft is accepted;
/// sessions that missed are rolled back (`Qwen4Model::rollback` per state) and their accepted
/// tokens are replayed at the front of their next pass. Output equals plain greedy at B=1..B=32.
/// Env: CAUTREO_NGRAM_K (max drafts, default 4), CAUTREO_NGRAM_N (4), CAUTREO_NGRAM_MIN (2).
fn cmd_multi_q4_ngram(
    model: &cautreo_models::Qwen4Model<source::AnySource>,
    prompts: &[Vec<u32>],
    ns: usize,
    p: usize,
    n: usize,
    o: &Opts,
    base_hwm: u64,
    base_anon: u64,
    t_all: std::time::Instant,
) -> Result<(), String> {
    use cautreo_models::Model;
    use std::time::Instant;
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let kmax = env("CAUTREO_NGRAM_K", 4).max(1);
    // keep one verify pass of the whole batch inside one weight pass: a session's feed is at
    // most `pending (<= 1+k) + 1 + k` rows, so cap k at (rows per session - 2)/2 unless
    // CAUTREO_NGRAM_KBATCH=0.
    let kmax = if std::env::var("CAUTREO_NGRAM_KBATCH").as_deref() == Ok("0") {
        kmax
    } else {
        let rows_per_sess = (256 / ns.max(1)).max(1);
        kmax.min(((rows_per_sess.saturating_sub(2)) / 2).max(1))
    };
    let n_max = env("CAUTREO_NGRAM_N", 4).max(1);
    let n_min = env("CAUTREO_NGRAM_MIN", 2).clamp(1, n_max);
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0usize, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b })
            .0 as u32
    };
    let mut sts: Vec<_> = (0..ns).map(|_| model.new_state()).collect();
    let mut hist: Vec<Vec<u32>> = prompts.to_vec();
    let mut idx: Vec<NgramIndex> = (0..ns).map(|_| NgramIndex::new(n_min, n_max)).collect();
    // prefill all sessions together (same path the non-ngram `multi` uses for the prompt)
    let tp = Instant::now();
    let cur: Vec<&[u32]> = prompts.iter().map(|q| q.as_slice()).collect();
    let lgs: Vec<Vec<f32>> = model.forward_multi(&cur, &mut sts)?;
    let prefill_s = tp.elapsed().as_secs_f64();
    let td = Instant::now();
    let mut outs: Vec<Vec<u32>> = (0..ns).map(|_| Vec::with_capacity(n)).collect();
    let mut tok: Vec<u32> = (0..ns).map(|s| argmax(&lgs[s])).collect();
    for s in 0..ns {
        outs[s].push(tok[s]);
        hist[s].push(tok[s]);
    }
    let mut marks: Vec<cautreo_models::Q4Mark> = (0..ns).map(|_| cautreo_models::Q4Mark::default()).collect();
    let mut pending: Vec<Vec<u32>> = (0..ns).map(|_| Vec::new()).collect();
    let mut drafts: Vec<Vec<u32>> = (0..ns).map(|_| Vec::new()).collect();
    let mut feed: Vec<Vec<u32>> = (0..ns).map(|_| Vec::new()).collect();
    let mut kcur: Vec<usize> = vec![kmax; ns];
    let mut miss: Vec<u32> = vec![0; ns];
    let mut cool: Vec<usize> = vec![0; ns];
    // per-session acceptance gate (CAUTREO_NGRAM_MINACC, default 0.5; 0 = always draft): the
    // token-level accept rate of the last 8 drafted passes of session s (accepted drafts /
    // drafted tokens). Below the threshold the session stops drafting for 8 passes, then probes
    // once so it can recover if its history starts to repeat again. The gate never changes the
    // output tokens — it only decides whether this session drafts on a pass.
    let minacc: f64 = std::env::var("CAUTREO_NGRAM_MINACC").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);
    let mut seen: Vec<Vec<(u32, u32)>> = (0..ns).map(|_| Vec::new()).collect();
    let mut gate_cd: Vec<usize> = vec![0; ns];
    let (mut passes, mut drafted, mut accepted, mut replayed) = (usize::from(false), 0, 0, 0);
    let mut gate_probes = 0usize;
    // rows of one chunk capped so the verify pass of all sessions fits the batch chunk: each
    // session's feed is at most 1 + k drafts (pending is replayed in the same pass)
    while outs.iter().any(|v| v.len() < n) {
        for s in 0..ns {
            if outs[s].len() >= n {
                continue; // finished: not fed, so no draft, no mark, no replay count
            }
            idx[s].update(&hist[s]);
            let room = n - outs[s].len() - 1;
            drafts[s].clear();
            if cool[s] > 0 {
                cool[s] -= 1;
            } else if room > 0 {
                // heuristic gate: keep drafting only while this session's recent drafts pay off
                let mut ok = true;
                if gate_cd[s] > 0 {
                    gate_cd[s] -= 1;
                    if gate_cd[s] > 0 {
                        ok = false;
                    } else {
                        gate_probes += 1;
                        seen[s].clear(); // fresh window after the cooldown
                    }
                } else if minacc > 0.0 && seen[s].len() >= 8 {
                    let hits: u32 = seen[s].iter().map(|x| x.0).sum();
                    let total: u32 = seen[s].iter().map(|x| x.1).sum();
                    if total > 0 && (hits as f64) / (total as f64) < minacc {
                        ok = false;
                        gate_cd[s] = 8;
                    }
                }
                if ok {
                    idx[s].draft(&hist[s], kcur[s].min(room), &mut drafts[s]);
                }
            }
            feed[s].clear();
            feed[s].extend_from_slice(&pending[s]);
            feed[s].push(tok[s]);
            feed[s].extend_from_slice(&drafts[s]);
            replayed += pending[s].len();
            if !drafts[s].is_empty() {
                model.mark(sts[s].as_ref(), &mut marks[s])?;
            }
        }
        // every session that is still generating feeds its pass; finished ones feed one pad
        // token (the model needs one non-empty list per session and their state must not move,
        // so finished sessions are fed a token that is then discarded — instead they are left
        // out of the batch and only the active ones are advanced).
        let active: Vec<usize> = (0..ns).filter(|&s| outs[s].len() < n).collect();
        let skips: Vec<usize> = active.iter().map(|&s| pending[s].len()).collect();
        let toks: Vec<&[u32]> = active.iter().map(|&s| feed[s].as_slice()).collect();
        let mut all: Vec<Box<dyn cautreo_models::State>> = std::mem::take(&mut sts);
        let mut asts: Vec<&mut dyn cautreo_models::State> = Vec::with_capacity(active.len());
        for (s, st) in all.iter_mut().enumerate() {
            if active.contains(&s) {
                asts.push(st.as_mut());
            }
        }
        let pr = model.forward_multi_logits(&toks, &mut asts, &skips);
        drop(asts);
        sts = all;
        let pred_lgs = pr?;
        passes += 1;
        for (i, &s) in active.iter().enumerate() {
            let d = &drafts[s];
            let predtok: Vec<u32> = pred_lgs[i].iter().map(|l| argmax(l)).collect();
            drafted += d.len();
            let mut j = 0;
            while j < d.len() && j < predtok.len() && d[j] == predtok[j] {
                j += 1;
            }
            accepted += j;
            if !d.is_empty() {
                seen[s].push((j as u32, d.len() as u32));
                if seen[s].len() > 8 {
                    seen[s].remove(0);
                }
                if j == d.len() {
                    kcur[s] = (kcur[s] + 1).min(kmax);
                    miss[s] = 0;
                } else {
                    kcur[s] = j.max(1).min(kmax);
                    if j == 0 {
                        miss[s] += 1;
                        cool[s] = (1usize << miss[s].min(4)) - 1;
                    } else {
                        miss[s] = 0;
                    }
                }
            }
            let next = predtok[j];
            if j < d.len() {
                model.rollback(sts[s].as_mut(), &marks[s])?;
                // the mark was taken before `pending` was fed: replay pending + tok + accepted
                let keep = pending[s].len() + 1 + j;
                pending[s].clear();
                pending[s].extend_from_slice(&feed[s][..keep]);
            } else {
                pending[s].clear();
            }
            for &t in &d[..j] {
                outs[s].push(t);
                hist[s].push(t);
            }
            if outs[s].len() < n {
                outs[s].push(next);
                hist[s].push(next);
                tok[s] = next;
            }
        }
    }
    let decode_s = td.elapsed().as_secs_f64();
    let wall = t_all.elapsed().as_secs_f64();
    if cautreo_models::prof::on() || cautreo_models::prof::on2() {
        eprintln!("prof {}", cautreo_models::prof::report());
        eprintln!("prof2 {}", cautreo_models::prof::report2());
    }
    let state_b: usize = sts.iter().map(|s| model.state_bytes(s.as_ref())).sum();
    let mut hashes = Vec::with_capacity(ns);
    for v in &outs {
        let mut h: u64 = 0xcbf29ce484222325;
        for t in v {
            for b in t.to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x100000001b3);
            }
        }
        hashes.push(format!("\"{h:016x}\""));
    }
    println!(
        "{{\"sessions\":{ns},\"threads\":{},\"prompt_len\":{p},\"n\":{n},\"wall_s\":{wall:.3},\"prefill_s\":{prefill_s:.3},\"decode_s\":{decode_s:.3},\"agg_tok_s\":{:.2},\"decode_tok_s\":{:.2},\"solo\":false,\"ngram\":true,\"kmax\":{kmax},\"n_max\":{n_max},\"n_min\":{n_min},\"passes\":{passes},\"drafted\":{drafted},\"accepted\":{accepted},\"replayed\":{replayed},\"minacc\":{minacc:.2},\"gate_cd\":{},\"hw_reprobes\":{gate_probes},\"hwm_kb\":{},\"anon_kb\":{},\"load_hwm_kb\":{base_hwm},\"load_anon_kb\":{base_anon},\"state_bytes\":{state_b},\"hashes\":[{}]}}",
        o.threads,
        (ns * n) as f64 / wall,
        (ns * n) as f64 / decode_s.max(1e-9),
        gate_cd.iter().sum::<usize>(),
        proc_kb("VmHWM:"),
        proc_kb("RssAnon:"),
        hashes.join(",")
    );
    Ok(())
}

/// Serves greedy requests from stdin, one per line: `n tok tok ...` (the full prompt as token
/// ids). Kept states are reused across requests and conversations (PromptCache, 05h).
/// Prints one JSON line per request. Env: CAUTREO_NOCACHE=1 recomputes every prompt;
/// CAUTREO_CACHE_MB (default 1024) caps the RAM of kept states.
fn cmd_chatserve(o: &Opts) -> Result<(), String> {
    use std::io::{BufRead, Write};
    let path = o.positional.first().ok_or("chatserve: missing model path")?;
    let mut model = load_model(Path::new(path), o.threads)?;
    if let Some(b) = std::env::var("CAUTREO_PREFILL_BATCH").ok().and_then(|v| v.parse().ok()) {
        model = model.with_prefill_batch(b);
    }
    // Message starts of the chat template are where states are worth keeping.
    let boundary = model
        .source()
        .tokenizer()
        .ok()
        .flatten()
        .and_then(|t| t.token_id("<|im_start|>"));
    let on = std::env::var("CAUTREO_NOCACHE").as_deref() != Ok("1");
    let mb: usize = std::env::var("CAUTREO_CACHE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
    let mut pc = cautreo_models::PromptCache::new(&model, boundary, mb << 20, on);
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let mut it = line.split_whitespace().map(|v| v.parse::<u32>());
        let Some(Ok(n)) = it.next() else { continue };
        let prompt: Vec<u32> = it.collect::<Result<_, _>>().map_err(|e| e.to_string())?;
        let r = pc.generate(&prompt, n as usize)?;
        let toks: Vec<String> = r.tokens.iter().map(|t| t.to_string()).collect();
        writeln!(
            out,
            "{{\"tokens\":[{}],\"reused\":{},\"prompt_n\":{},\"prompt_ms\":{:.1},\"gen_ms\":{:.1},\"cache_mb\":{:.1},\"hwm_kb\":{},\"anon_kb\":{},\"boundary\":{}}}",
            toks.join(","),
            r.reused,
            r.prefilled,
            r.prompt_s * 1e3,
            r.gen_s * 1e3,
            r.cache_bytes as f64 / 1048576.0,
            proc_kb("VmHWM:"),
            proc_kb("RssAnon:"),
            boundary.map_or(-1, |b| b as i64)
        )
        .map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn cmd_cpu() {
    let be = cautreo_kernels::detect();
    println!("arch: {}", std::env::consts::ARCH);
    println!("cpu: {}", cpu_name());
    println!("features: {}", cpu_features().join(" "));
    println!("backend: {}", be.name());
    match cautreo_kernels::parallel::pinned_mask() {
        Some(m) => println!("pinned_p_mask: {m:#x}"),
        None => println!("pinned_p_mask: none"),
    }
}

/// Prints the token ids of `--prompt` (tokenizer check against llama.cpp).
fn cmd_tokenize(o: &Opts) -> Result<(), String> {
    let path = o.positional.first().ok_or("tokenize: missing model path")?;
    let src = cautreo_formats::gguf::GgufFile::open(Path::new(path)).map_err(|e| e.to_string())?;
    let tok = cautreo_formats::tokenizer::BpeTokenizer::from_source(&src).map_err(|e| e.to_string())?;
    let ids = tok.encode(o.prompt.as_deref().ok_or("tokenize: --prompt needed")?).map_err(|e| e.to_string())?;
    println!("{ids:?}");
    Ok(())
}

fn cmd_run_q4(o: &Opts, src: source::AnySource) -> Result<(), String> {
    use cautreo_models::Model;
    let model = cautreo_models::Qwen4Model::load_with_backend(src, backend(o.threads))?;
    let prompt: Vec<u32> = o.prompt_ids.clone().ok_or("qwen4exp: use --prompt-ids")?;
    let argmax = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::MIN), |b, (k, x)| if *x > b.1 { (k, *x) } else { b }).0 as u32;
    if let Ok(tf) = std::env::var("CAUTREO_TF") {
        let txt = std::fs::read_to_string(&tf).map_err(|e| format!("{tf}: {e}"))?;
        let gen: Vec<u32> = txt.split(|c: char| !c.is_ascii_digit()).filter(|w| !w.is_empty()).map(|w| w.parse().unwrap()).collect();
        let n = o.n.unwrap_or(gen.len()).min(gen.len());
        let mut full = prompt.clone();
        full.extend_from_slice(&gen[..n]);
        let mut st = model.new_state();
        let p0 = prompt.len() - 1;
        let (mut hits, mut first_miss, mut miss) = (0usize, None, Vec::new());
        let t0 = std::time::Instant::now();
        model.forward_each(&full[..full.len() - 1], st.as_mut(), &mut |i, l| {
            if i >= p0 {
                dump_logits(l);
                let a = argmax(l);
                if std::env::var_os("CAUTREO_TFV").is_some() {
                    let r = full[i + 1] as usize;
                    let rank = l.iter().filter(|x| **x > l[r]).count();
                    eprintln!("tfv {} ref={} top={} rank={} gap={:.3}", i - p0, r, a, rank, l[a as usize] - l[r]);
                }
                if a == full[i + 1] {
                    hits += 1;
                } else {
                    if first_miss.is_none() {
                        first_miss = Some(i - p0);
                    }
                    miss.push(i - p0);
                }
            }
        })?;
        if cautreo_models::prof::on() {
            eprintln!("prof {}", cautreo_models::prof::report());
        }
        eprintln!(
            "{{\"engine\":\"cautreo-tf\",\"n_prompt\":{},\"n_ref\":{n},\"top1_hits\":{hits},\"first_miss\":{:?},\"misses\":{:?},\"secs\":{:.2}}}",
            prompt.len(), first_miss.map(|v| v as i64).unwrap_or(-1), miss, t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    if let Ok(k) = std::env::var("CAUTREO_NGRAM_Q4") {
        if k.parse::<usize>().map(|v| v > 0).unwrap_or(k == "1") {
            // CAUTREO_NGRAM_Q4 = on/off; the max drafted tokens is CAUTREO_NGRAM_K (default 4).
            let kmax = std::env::var("CAUTREO_NGRAM_K").ok().and_then(|v| v.parse::<usize>().ok()).filter(|v| *v > 0).unwrap_or(4);
            return timed_ngram_q4(&model, &prompt, o.n.unwrap_or(16), kmax);
        }
    }
    if std::env::var_os("CAUTREO_TIMING").is_some() {
        let r = timed_greedy(&model, &prompt, o.n.unwrap_or(16));
        eprintln!("experts {:?}", model.expert_store().stats());
        return r;
    }
    if std::env::var_os("CAUTREO_MTP_PROBE").is_some() {
        return mtp_probe_q4(&model, &prompt, o.n.unwrap_or(0));
    }
    let mut st = model.new_state();
    let mut lg = model.forward(&prompt, st.as_mut())?;
    dump_logits(&lg);
    let mut out = Vec::new();
    for _ in 0..o.n.unwrap_or(16) {
        let t = argmax(&lg);
        out.push(t);
        lg = model.forward(&[t], st.as_mut())?;
        dump_logits(&lg);
    }
    println!("{out:?}");
    if std::env::var_os("CAUTREO_STATE_BYTES").is_some() {
        eprintln!("state_bytes={}", model.state_bytes(st.as_ref()));
    }
    Ok(())
}

/// MTP (nextn) teacher-forced validation (`CAUTREO_MTP_PROBE`, needs `CAUTREO_MTP=1`): runs the
/// trunk over `prompt` and captures the residual `h_nextn` of every position; then feeds the draft
/// block position by position — pair `(tok_p, h_{p-1})` at position `p` (position 0 with a zero
/// hidden, as llama.cpp `graph_mtp`) — and reports how often the draft block's argmax equals the
/// trunk's argmax at the same position, and how often each equals the real next token.
/// `-n` appends `n` greedy tokens to the prompt first (teacher-forced continuation), so the
/// positions include generated text as well as prompt text.
fn mtp_probe_q4(
    model: &cautreo_models::Qwen4Model<source::AnySource>,
    prompt: &[u32],
    n_gen: usize,
) -> Result<(), String> {
    use cautreo_models::Model;
    use std::time::Instant;
    let argmax = |v: &[f32]| {
        v.iter().enumerate().fold((0usize, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0 as u32
    };
    let mut mc = model.mtp_cache().ok_or("MTP block not loaded: set CAUTREO_MTP=1")?;
    // teacher-forced sequence: prompt + n_gen greedy tokens from the trunk
    let mut seq: Vec<u32> = prompt.to_vec();
    if n_gen > 0 {
        let mut st = model.new_state();
        let mut lg = model.forward(prompt, st.as_mut())?;
        for _ in 0..n_gen {
            let t = argmax(&lg);
            seq.push(t);
            lg = model.forward(&[t], st.as_mut())?;
        }
    }
    let (logits, resid) = model.forward_all_with_residual(&seq, model.new_state().as_mut())?;
    let t0 = Instant::now();
    let hcd = resid[0].len();
    let zero = vec![0f32; hcd];
    let (mut hits_main, mut hits_next_main, mut hits_next_mtp, mut npos) = (0usize, 0usize, 0usize, 0usize);
    let mut drafted_at: Vec<u32> = Vec::new();
    for p in 0..seq.len() {
        let hp = if p == 0 { &zero[..] } else { &resid[p - 1][..] };
        let (lg, _) = model.mtp_step(&mut mc, seq[p], hp, p)?;
        if p == 0 {
            continue;
        }
        let mt = argmax(&lg);
        let tr = argmax(&logits[p]);
        npos += 1;
        if mt == tr {
            hits_main += 1;
        }
        if p + 1 < seq.len() {
            if tr == seq[p + 1] {
                hits_next_main += 1;
            }
            if mt == seq[p + 1] {
                hits_next_mtp += 1;
            }
        }
        if p == seq.len() - 1 {
            drafted_at.push(mt);
        }
    }
    let pct = |a: usize, b: usize| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };
    eprintln!(
        "{{\"engine\":\"cautreo-mtp-probe\",\"n_seq\":{},\"n_positions\":{npos},\"top1_hit_vs_trunk\":{hits_main},\"top1_hit_pct\":{:.2},\"trunk_hit_next\":{hits_next_main},\"trunk_hit_next_pct\":{:.2},\"mtp_hit_next\":{hits_next_mtp},\"mtp_hit_next_pct\":{:.2},\"mtp_argmax_last\":{:?},\"secs\":{:.2}}}",
        seq.len(),
        pct(hits_main, npos),
        pct(hits_next_main, npos),
        pct(hits_next_mtp, npos),
        drafted_at,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// `CAUTREO_DUMP_LOGITS=<path>`: writes a header `"Q4L1"` + u32 vocab, then one f32-LE row of
/// `vocab` logits per generated step (file truncated at the first step of the process).
fn dump_logits(l: &[f32]) {
    let Ok(path) = std::env::var("CAUTREO_DUMP_LOGITS") else { return };
    use std::io::Write;
    static FIRST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    let first = FIRST.swap(false, std::sync::atomic::Ordering::SeqCst);
    if first {
        let mut h = Vec::with_capacity(8);
        h.extend_from_slice(b"Q4L1");
        h.extend_from_slice(&(l.len() as u32).to_le_bytes());
        let _ = std::fs::write(&path, &h);
    }
    let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(&path) else { return };
    let mut b = Vec::with_capacity(l.len() * 4);
    for v in l {
        b.extend_from_slice(&v.to_le_bytes());
    }
    let _ = f.write_all(&b);
}

fn cmd_run(o: &Opts) -> Result<(), String> {
    let path = o.positional.first().ok_or("run: missing model path")?;
    {
        let src = source::open_source(Path::new(path))?;
        use cautreo_formats::ModelSource;
        if matches!(src.meta("general.architecture"), Some(cautreo_formats::MetaValue::Str(a)) if a == "qwen4exp") {
            return cmd_run_q4(o, src);
        }
    }
    let model = load_model(Path::new(path), o.threads)?;
    let tok = model.source().tokenizer().ok().flatten();
    let prompt: Vec<u32> = match (&o.prompt_ids, &o.prompt) {
        (Some(ids), None) => ids.clone(),
        (None, Some(text)) => {
            let t = tok
                .as_ref()
                .ok_or("--prompt needs a tokenizer in the model; use --prompt-ids")?;
            t.encode(text).map_err(|e| e.to_string())?
        }
        _ => return Err("run: give exactly one of --prompt-ids or --prompt".into()),
    };
    if let Ok(tf) = std::env::var("CAUTREO_TF") {
        // teacher forcing: does our argmax at each position equal the reference's next token?
        use cautreo_models::Model;
        let txt = std::fs::read_to_string(&tf).map_err(|e| format!("{tf}: {e}"))?;
        let gen: Vec<u32> = txt.split(|c: char| !c.is_ascii_digit()).filter(|w| !w.is_empty()).map(|w| w.parse().unwrap()).collect();
        let mut full = prompt.clone();
        full.extend_from_slice(&gen);
        let mut st = model.new_state();
        let p0 = prompt.len() - 1;
        let mut hits = 0usize;
        let mut first_miss = None;
        let t0 = std::time::Instant::now();
        model.forward_each(&full[..full.len() - 1], st.as_mut(), &mut |i, l| {
            if i >= p0 {
                let a = l.iter().enumerate().fold((0usize, f32::MIN), |b, (k, x)| if *x > b.1 { (k, *x) } else { b }).0 as u32;
                if a == full[i + 1] {
                    hits += 1;
                } else if first_miss.is_none() {
                    first_miss = Some(i - p0);
                }
            }
        })?;
        eprintln!(
            "{{\"engine\":\"cautreo-tf\",\"n_prompt\":{},\"n_ref\":{},\"top1_hits\":{hits},\"first_miss\":{:?},\"secs\":{:.2},\"state_bytes\":{}}}",
            prompt.len(), gen.len(), first_miss.map(|v| v as i64).unwrap_or(-1), t0.elapsed().as_secs_f64(),
            model.state_bytes(st.as_ref())
        );
        return Ok(());
    }
    if let Some(k) = std::env::var("CAUTREO_NGRAM").ok().and_then(|v| v.parse::<usize>().ok()) {
        if k > 0 {
            return timed_ngram(&model, &prompt, o.n.unwrap_or(16), k);
        }
    }
    if std::env::var_os("CAUTREO_TIMING").is_some() {
        return timed_greedy(&model, &prompt, o.n.unwrap_or(16));
    }
    let mut sampler = Sampler::new(SamplerConfig::greedy());
    let ids = generate(
        &model,
        &prompt,
        o.n.unwrap_or(16),
        &mut sampler,
        tok.as_ref().and_then(|t| t.eos),
    )?;
    println!("{ids:?}");
    if let Some(t) = &tok {
        if let Ok(text) = t.decode(&ids) {
            println!("{text}");
        }
    }
    Ok(())
}

/// Greedy decode that ignores EOS and reports prefill/decode wall time on stderr (JSON),
/// for like-for-like comparison with the llama.cpp harness.
fn timed_greedy<M: cautreo_models::Model>(m: &M, prompt: &[u32], n: usize) -> Result<(), String> {
    use std::time::Instant;
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0usize, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b })
            .0 as u32
    };
    // CAUTREO_LOGHASH=1: FNV-1a over the bits of every logit, to prove two builds or modes
    // compute bit-identical logits (not just the same argmax).
    let want_hash = std::env::var("CAUTREO_LOGHASH").as_deref() == Ok("1");
    let mut h: u64 = 0xcbf29ce484222325;
    let mut hash = |v: &[f32]| {
        if want_hash {
            for x in v {
                for b in x.to_bits().to_le_bytes() {
                    h = (h ^ b as u64).wrapping_mul(0x100000001b3);
                }
            }
        }
    };
    let mut st = m.new_state();
    let mut out = Vec::with_capacity(n);
    let t0 = Instant::now();
    let lg = m.forward(prompt, st.as_mut())?;
    let mut tok = argmax(&lg);
    let tp = t0.elapsed().as_secs_f64();
    hash(&lg);
    out.push(tok);
    let mut tw = 0f64;
    let t1 = Instant::now();
    for _ in 1..n {
        let lg = m.forward(&[tok], st.as_mut())?;
        tok = argmax(&lg);
        let th = Instant::now();
        hash(&lg);
        tw += th.elapsed().as_secs_f64();
        out.push(tok);
    }
    let td = t1.elapsed().as_secs_f64() - tw;
    if want_hash {
        eprintln!("loghash {h:016x}");
    }
    if cautreo_models::prof::on() || cautreo_models::prof::on2() {
        eprintln!("prof {}", cautreo_models::prof::report());
        eprintln!("prof2 {}", cautreo_models::prof::report2());
    }
    println!("{out:?}");
    eprintln!(
        "{{\"engine\":\"cautreo\",\"prefill_s\":{tp:.5},\"decode_s\":{td:.5},\"n_prompt\":{},\"n_gen\":{n}}}",
        prompt.len()
    );
    Ok(())
}

/// Prompt-lookup ("n-gram") drafts: the longest recent suffix of the history (`n_max` down to
/// `n_min` tokens) that occurred before proposes the tokens that followed it then.
/// Separator between requests in the remembered n-gram log (never a real token id).
const MEM_SEP: u32 = u32::MAX;
/// Tokens kept in the remembered log (4 MiB on disk); oldest requests are dropped first.
const MEM_CAP: usize = 1 << 20;

fn mem_load(p: &str) -> Vec<u32> {
    std::fs::read(p)
        .map(|b| b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        .unwrap_or_default()
}

fn mem_save(p: &str, mut log: Vec<u32>, add: &[u32]) -> Result<(), String> {
    log.extend_from_slice(add);
    log.push(MEM_SEP);
    if log.len() > MEM_CAP {
        let cut = log.len() - MEM_CAP;
        let s = log[cut..].iter().position(|&t| t == MEM_SEP).map(|i| cut + i + 1).unwrap_or(cut);
        log.drain(..s);
    }
    let bytes: Vec<u8> = log.iter().flat_map(|t| t.to_le_bytes()).collect();
    let tmp = format!("{p}.tmp");
    std::fs::write(&tmp, &bytes).map_err(|e| format!("ngram mem: {e}"))?;
    std::fs::rename(&tmp, p).map_err(|e| format!("ngram mem: {e}"))
}

struct NgramIndex {
    n_min: usize,
    n_max: usize,
    /// one map per suffix length: hash of the n tokens -> position right after their latest end
    maps: Vec<std::collections::HashMap<u64, usize>>,
    /// positions `< indexed` already have their n-grams (ending there) in the maps
    indexed: usize,
}

impl NgramIndex {
    fn new(n_min: usize, n_max: usize) -> Self {
        Self { n_min, n_max, maps: (0..=n_max).map(|_| Default::default()).collect(), indexed: 0 }
    }
    fn key(t: &[u32]) -> u64 {
        t.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
    }
    /// Indexes n-grams ending before the last token (each has a known follower).
    fn update(&mut self, h: &[u32]) {
        while self.indexed + 1 < h.len() {
            let end = self.indexed; // n-gram ends at `end`, follower at end+1
            for n in self.n_min..=self.n_max {
                if end + 1 >= n {
                    self.maps[n].insert(Self::key(&h[end + 1 - n..=end]), end + 1);
                }
            }
            self.indexed += 1;
        }
    }
    /// Like `draft`, but also looks in the remembered log of earlier requests (`mem` = index
    /// over `src`). Longest suffix first; at equal length the current request wins.
    /// Returns 0 = no draft, 1 = from this request, 2 = from memory.
    fn draft_mem(&self, h: &[u32], mem: Option<(&NgramIndex, &[u32])>, k: usize, out: &mut Vec<u32>) -> u8 {
        out.clear();
        if k == 0 {
            return 0;
        }
        for n in (self.n_min..=self.n_max).rev() {
            if h.len() < n {
                continue;
            }
            let suf = &h[h.len() - n..];
            let key = Self::key(suf);
            if let Some(&q) = self.maps[n].get(&key) {
                if q >= n && &h[q - n..q] == suf {
                    let end = (q + k).min(h.len());
                    out.extend_from_slice(&h[q..end]);
                    if !out.is_empty() {
                        return 1;
                    }
                }
            }
            if let Some((mi, src)) = mem {
                if let Some(&q) = mi.maps.get(n).and_then(|m| m.get(&key)) {
                    if q >= n && q < src.len() && &src[q - n..q] == suf {
                        for &t in &src[q..(q + k).min(src.len())] {
                            if t == MEM_SEP {
                                break;
                            }
                            out.push(t);
                        }
                        if !out.is_empty() {
                            return 2;
                        }
                    }
                }
            }
        }
        0
    }
    #[allow(dead_code)]
    fn draft(&self, h: &[u32], k: usize, out: &mut Vec<u32>) {
        out.clear();
        if k == 0 {
            return;
        }
        for n in (self.n_min..=self.n_max).rev() {
            if h.len() < n {
                continue;
            }
            let suf = &h[h.len() - n..];
            if let Some(&q) = self.maps[n].get(&Self::key(suf)) {
                if q >= n && &h[q - n..q] == suf {
                    let end = (q + k).min(h.len());
                    out.extend_from_slice(&h[q..end]);
                    if !out.is_empty() {
                        return;
                    }
                }
            }
        }
    }
}

/// Greedy decode with n-gram speculation (env CAUTREO_NGRAM = max drafted tokens per step,
/// CAUTREO_NGRAM_N = longest suffix looked up, default 4, CAUTREO_NGRAM_MIN default 2).
/// Drafts are checked in one batched pass; on a miss the state is rolled back (attention KV
/// truncated, linear recurrence restored) and the accepted tokens are replayed at the front of
/// the next pass, so a miss costs no extra pass. Output equals plain greedy decoding up to the
/// rounding of the batched kernels. Same stderr JSON as `timed_greedy`, plus acceptance counts.
fn timed_ngram<S: ModelSource + Send + Sync>(
    m: &DecoderModel<S>,
    prompt: &[u32],
    n: usize,
    kmax: usize,
) -> Result<(), String> {
    use cautreo_models::Model;
    use std::time::Instant;
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let n_max = env("CAUTREO_NGRAM_N", 4).max(1);
    let n_min = env("CAUTREO_NGRAM_MIN", 2).clamp(1, n_max);
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0usize, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b })
            .0 as u32
    };
    let mut st = m.new_state();
    let mut out: Vec<u32> = Vec::with_capacity(n + kmax + 1);
    let mut hist: Vec<u32> = prompt.to_vec();
    let mut idx = NgramIndex::new(n_min, n_max);
    // CAUTREO_NGRAM_MEM=path: remembered tokens of earlier requests, kept across runs
    let mem_path = std::env::var("CAUTREO_NGRAM_MEM").ok();
    let tm = Instant::now();
    let mem_log = mem_path.as_deref().map(mem_load).unwrap_or_default();
    let mut mem_idx = NgramIndex::new(n_min, n_max);
    mem_idx.update(&mem_log);
    let mem_load_ms = tm.elapsed().as_secs_f64() * 1e3;
    let mem_tokens = mem_log.len();
    let (mut src_cur, mut src_mem, mut acc_mem) = (0usize, 0usize, 0usize);
    let t0 = Instant::now();
    let lg = m.forward(prompt, st.as_mut())?;
    let mut tok = argmax(&lg);
    let tp = t0.elapsed().as_secs_f64();
    out.push(tok);
    hist.push(tok);
    let (mut passes, mut drafted, mut accepted, mut replayed) = (0usize, 0usize, 0usize, 0usize);
    let mut mark = cautreo_models::Mark::default();
    if std::env::var("CAUTREO_NGRAM_BENCH").as_deref() == Ok("1") {
        // cost of one pass by length, and whether batched logits equal step-by-step logits
        m.mark(st.as_ref(), &mut mark)?;
        let toks: Vec<u32> = prompt[prompt.len().saturating_sub(17)..].to_vec();
        let mut seq = Vec::new();
        for &t in &toks[..9] {
            let lg = m.forward(&[t], st.as_mut())?;
            seq.push(lg);
        }
        m.rollback(st.as_mut(), &mark)?;
        let mut bat = Vec::new();
        m.forward_each(&toks[..9], st.as_mut(), &mut |_, l| bat.push(l.to_vec()))?;
        m.rollback(st.as_mut(), &mark)?;
        for (i, (a, b)) in seq.iter().zip(&bat).enumerate() {
            let md = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            eprintln!("pos {i}: argmax {} vs {}, max|diff| {md:.5}", argmax(a), argmax(b));
        }
        for &l in &[1usize, 2, 3, 5, 9, 17] {
            let mut best = f64::MAX;
            for _ in 0..3 {
                let t = Instant::now();
                m.forward_each(&toks[..l], st.as_mut(), &mut |_, _| {})?;
                best = best.min(t.elapsed().as_secs_f64());
                let t2 = Instant::now();
                m.rollback(st.as_mut(), &mark)?;
                if l == 1 { eprintln!("rollback {:.2} ms", t2.elapsed().as_secs_f64() * 1e3); }
            }
            eprintln!("len {l}: {:.1} ms", best * 1e3);
        }
        let t = Instant::now();
        m.mark(st.as_ref(), &mut mark)?;
        eprintln!("mark {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
        return Ok(());
    }
    let mut pending: Vec<u32> = Vec::new(); // accepted tokens the state has not seen yet
    let mut draft: Vec<u32> = Vec::new();
    let mut feed: Vec<u32> = Vec::new();
    let mut preds: Vec<u32> = Vec::new();
    let (mut kcur, mut miss, mut cool) = (kmax, 0u32, 0usize);
    let t1 = Instant::now();
    while out.len() < n {
        idx.update(&hist);
        let room = n - out.len() - 1;
        let mut srcd = 0u8;
        if cool > 0 {
            cool -= 1;
            draft.clear();
        } else {
            let mem = if mem_log.is_empty() { None } else { Some((&mem_idx, &mem_log[..])) };
            srcd = idx.draft_mem(&hist, mem, kcur.min(room), &mut draft);
            match srcd {
                1 => src_cur += 1,
                2 => src_mem += 1,
                _ => {}
            }
        }
        feed.clear();
        feed.extend_from_slice(&pending);
        feed.push(tok);
        feed.extend_from_slice(&draft);
        let off = pending.len();
        replayed += off;
        if !draft.is_empty() {
            m.mark(st.as_ref(), &mut mark)?;
        }
        preds.clear();
        if feed.len() == 1 {
            let lg = m.forward(&feed, st.as_mut())?;
            preds.push(argmax(&lg));
        } else {
            m.forward_each(&feed, st.as_mut(), &mut |i, l| {
                if i >= off {
                    preds.push(argmax(l));
                }
            })?;
        }
        passes += 1;
        drafted += draft.len();
        let mut j = 0;
        while j < draft.len() && draft[j] == preds[j] {
            j += 1;
        }
        accepted += j;
        if srcd == 2 {
            acc_mem += j;
        }
        if !draft.is_empty() {
            // adaptive length; after a pass where nothing was accepted, back off drafting
            if j == draft.len() {
                kcur = (kcur + 1).min(kmax);
                miss = 0;
            } else {
                kcur = j.max(1).min(kmax);
                if j == 0 {
                    miss += 1;
                    cool = (1usize << miss.min(4)) - 1;
                } else {
                    miss = 0;
                }
            }
        }
        let next = preds[j];
        if j < draft.len() {
            // state holds pending+tok+all drafts; keep only up to the mark, replay tok+accepted
            // the mark precedes the whole feed, so the old pending tokens are replayed too
            m.rollback(st.as_mut(), &mark)?;
            pending.clear();
            pending.extend_from_slice(&feed[..off + 1 + j]);
        } else {
            pending.clear();
        }
        for &t in &draft[..j] {
            out.push(t);
            hist.push(t);
        }
        out.push(next);
        hist.push(next);
        tok = next;
    }
    out.truncate(n);
    let td = t1.elapsed().as_secs_f64();
    let mut mem_save_ms = 0.0;
    if let Some(p) = &mem_path {
        let ts = Instant::now();
        let mut add = prompt.to_vec();
        add.extend_from_slice(&out);
        mem_save(p, mem_log, &add)?;
        mem_save_ms = ts.elapsed().as_secs_f64() * 1e3;
    }
    println!("{out:?}");
    eprintln!(
        "{{\"mem_tokens\":{mem_tokens},\"mem_load_ms\":{mem_load_ms:.2},\"mem_save_ms\":{mem_save_ms:.2},\"drafts_cur\":{src_cur},\"drafts_mem\":{src_mem},\"accepted_mem\":{acc_mem}}}"
    );
    eprintln!(
        "{{\"engine\":\"cautreo-ngram\",\"prefill_s\":{tp:.5},\"decode_s\":{td:.5},\"n_prompt\":{},\"n_gen\":{n},\"passes\":{passes},\"drafted\":{drafted},\"accepted\":{accepted},\"replayed\":{replayed},\"kmax\":{kmax},\"n_max\":{n_max},\"n_min\":{n_min}}}",
        prompt.len()
    );
    Ok(())
}

/// Greedy decode of a `qwen4exp` model with prompt-lookup (n-gram) speculation. Same algorithm as
/// `timed_ngram` (draft up to `kmax` tokens from the longest suffix `n_max..n_min` of the history,
/// verify the whole batch in one `forward_logits` pass, accept the matching prefix, roll back the
/// state on a miss and replay the accepted tokens at the front of the next pass). Env knobs:
/// CAUTREO_NGRAM_Q4 = 1 (or kmax), CAUTREO_NGRAM_N default 4, CAUTREO_NGRAM_MIN default 2.
/// Stderr JSON matches `timed_ngram` plus `loghash` when CAUTREO_LOGHASH=1.
fn timed_ngram_q4<S: cautreo_formats::ModelSource + Send + Sync>(
    m: &cautreo_models::Qwen4Model<S>,
    prompt: &[u32],
    n: usize,
    kmax: usize,
) -> Result<(), String> {
    use std::time::Instant;
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let n_max = env("CAUTREO_NGRAM_N", 4).max(1);
    let n_min = env("CAUTREO_NGRAM_MIN", 2).clamp(1, n_max);
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0usize, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b })
            .0 as u32
    };
    let want_hash = std::env::var("CAUTREO_LOGHASH").as_deref() == Ok("1");
    let mut h: u64 = 0xcbf29ce484222325;
    let hash = |v: &[f32], h: &mut u64| {
        if want_hash {
            for x in v {
                for b in x.to_bits().to_le_bytes() {
                    *h = (*h ^ b as u64).wrapping_mul(0x100000001b3);
                }
            }
        }
    };
    use cautreo_models::Model;
    let mut st = m.new_state();
    let mut out: Vec<u32> = Vec::with_capacity(n + kmax + 1);
    let mut hist: Vec<u32> = prompt.to_vec();
    let mut idx = NgramIndex::new(n_min, n_max);
    let t0 = Instant::now();
    // prefill + first token, exactly like `timed_greedy`: last prompt position's logits
    let lgs = m.forward_logits(prompt, st.as_mut(), prompt.len().saturating_sub(1))?;
    let lg0 = lgs.last().ok_or("qwen4 ngram: empty prefill logits")?;
    let mut tok = argmax(lg0);
    hash(lg0, &mut h);
    let tp = t0.elapsed().as_secs_f64();
    out.push(tok);
    hist.push(tok);
    let (mut passes, mut drafted, mut accepted, mut replayed) = (0usize, 0usize, 0usize, 0usize);
    let mut mark = cautreo_models::Q4Mark::default();
    let mut pending: Vec<u32> = Vec::new();
    let mut draft: Vec<u32> = Vec::new();
    let mut feed: Vec<u32> = Vec::new();
    let mut preds: Vec<Vec<f32>> = Vec::new();
    let (mut kcur, mut miss, mut cool) = (kmax, 0u32, 0usize);
    let t1 = Instant::now();
    while out.len() < n {
        idx.update(&hist);
        let room = n - out.len() - 1;
        if cool > 0 {
            cool -= 1;
            draft.clear();
        } else {
            idx.draft(&hist, kcur.min(room), &mut draft);
        }
        feed.clear();
        feed.extend_from_slice(&pending);
        feed.push(tok);
        feed.extend_from_slice(&draft);
        let off = pending.len();
        replayed += off;
        if !draft.is_empty() {
            m.mark(st.as_ref(), &mut mark)?;
        }
        preds.clear();
        if feed.len() == 1 {
            let lg = m.forward_logits(&feed, st.as_mut(), 0)?;
            preds.push(lg.into_iter().next().ok_or("qwen4 ngram: no logits")?);
        } else {
            preds = m.forward_logits(&feed, st.as_mut(), off)?;
        }
        if want_hash {
            for l in &preds {
                hash(l, &mut h);
            }
        }
        passes += 1;
        drafted += draft.len();
        let mut predtok: Vec<u32> = preds.iter().map(|l| argmax(l)).collect();
        let mut j = 0;
        while j < draft.len() && draft[j] == predtok[j] {
            j += 1;
        }
        accepted += j;
        if !draft.is_empty() {
            if j == draft.len() {
                kcur = (kcur + 1).min(kmax);
                miss = 0;
            } else {
                kcur = j.max(1).min(kmax);
                if j == 0 {
                    miss += 1;
                    cool = (1usize << miss.min(4)) - 1;
                } else {
                    miss = 0;
                }
            }
        }
        let next = predtok.remove(j);
        if j < draft.len() {
            m.rollback(st.as_mut(), &mark)?;
            pending.clear();
            pending.extend_from_slice(&feed[..off + 1 + j]);
        } else {
            pending.clear();
        }
        for &t in &draft[..j] {
            out.push(t);
            hist.push(t);
        }
        out.push(next);
        hist.push(next);
        tok = next;
    }
    out.truncate(n);
    let td = t1.elapsed().as_secs_f64();
    if want_hash {
        eprintln!("loghash {h:016x}");
    }
    if cautreo_models::prof::on() || cautreo_models::prof::on2() {
        eprintln!("prof {}", cautreo_models::prof::report());
        eprintln!("prof2 {}", cautreo_models::prof::report2());
    }
    println!("{out:?}");
    eprintln!(
        "{{\"engine\":\"cautreo-ngram-q4\",\"prefill_s\":{tp:.5},\"decode_s\":{td:.5},\"n_prompt\":{},\"n_gen\":{n},\"passes\":{passes},\"drafted\":{drafted},\"accepted\":{accepted},\"replayed\":{replayed},\"kmax\":{kmax},\"n_max\":{n_max},\"n_min\":{n_min}}}",
        prompt.len()
    );
    Ok(())
}

fn model_label(path: &Path) -> String {
    let p = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let name = if path.is_dir() {
        p.file_name()
    } else {
        p.file_stem()
    };
    name.map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".into())
}

fn parity_report(
    label: &str,
    src_info: (&str, String, f64),
    stats: &parity::Stats,
    threads: usize,
    command: String,
) -> serde_json::Value {
    let date = today();
    serde_json::json!({
        "schema": 1,
        "name": format!("parity_{label}"),
        "date": date,
        "commit": git_commit(),
        "runner": {
            "os": std::env::consts::OS,
            "cpu": cpu_name(),
            "features": cpu_features(),
            "threads": threads,
            "ram_gb": ram_gb(),
        },
        "model": {
            "id": label,
            "weights_sha256": src_info.0,
            "dtype": src_info.1,
            "true_bpw": src_info.2,
        },
        "metrics": {
            "top1_agree": stats.top1_agree,
            "topk_overlap": stats.topk_overlap,
            "max_abs_logprob_diff": stats.max_abs_logprob_diff,
            "positions": stats.positions,
        },
        "command": command,
        "label": "MEASURED",
    })
}

/// Returns the process exit code (non-zero when top-1 agreement is below 0.99).
fn cmd_parity(o: &Opts, argv: &[String]) -> Result<i32, String> {
    let path = Path::new(o.positional.first().ok_or("parity: missing model path")?);
    let vdir = o
        .vectors
        .as_ref()
        .ok_or("parity: --vectors <dir> is required")?;
    let (ids, refv) = parity::load_vectors(Path::new(vdir))?;
    let model = load_model(path, o.threads)?;
    let stats = parity::compare(&model, &ids, &refv, o.positions)?;
    let src = model.source();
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
    let report = parity_report(
        &model_label(path),
        (src.weights_sha256(), largest.1, bpw),
        &stats,
        o.threads,
        format!("cautreo {}", argv.join(" ")),
    );
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    println!("{text}");
    if let Some(out) = &o.out {
        std::fs::write(out, format!("{text}\n")).map_err(|e| format!("{out}: {e}"))?;
    }
    Ok(if stats.top1_agree < 0.99 { 1 } else { 0 })
}

/// Perplexity over a text file; prints and optionally writes a bench-schema JSON.
fn cmd_ppl(o: &Opts, argv: &[String]) -> Result<(), String> {
    let path = Path::new(o.positional.first().ok_or("ppl: missing model path")?);
    let file = o
        .text_file
        .as_ref()
        .ok_or("ppl: --text-file <f> is required")?;
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let (ctx, stride) = (o.ctx.unwrap_or(512), o.stride);
    let stride = stride.unwrap_or(ctx);
    let model = load_model(path, o.threads)?;
    let tok = match &o.tokenizer {
        Some(dir) => ppl::hf_tokenizer(dir)?,
        None => model
            .source()
            .tokenizer()?
            .ok_or("ppl: the model has no tokenizer; pass --tokenizer <hf_dir>")?,
    };
    let ids = ppl::tokenize_budget(&tok, &text, o.max_tokens)?;
    let t0 = std::time::Instant::now();
    let stats = ppl::perplexity(&model, &ids, ctx, stride)?;
    cautreo_models::ffn_probe::write_stats();
    let secs = t0.elapsed().as_secs_f64();
    let src = model.source();
    let (bpw, dtype) = ppl::weight_stats(src.tensors());
    let set = o.set.clone().unwrap_or_else(|| {
        Path::new(file)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "text".into())
    });
    let label = model_label(path);
    let report = serde_json::json!({
        "schema": 1,
        "name": format!("ppl_{label}"),
        "date": today(),
        "commit": git_commit(),
        "runner": {
            "os": std::env::consts::OS,
            "cpu": cpu_name(),
            "features": cpu_features(),
            "threads": o.threads,
            "ram_gb": ram_gb(),
        },
        "model": {
            "id": label,
            "weights_sha256": src.weights_sha256(),
            "dtype": dtype,
            "true_bpw": bpw,
        },
        "metrics": {
            "ppl": {"set": set, "value": stats.ppl()},
            "nll_mean": stats.mean_nll(),
            "tokens_scored": stats.tokens_scored,
            "tokens_total": ids.len(),
            "windows": stats.windows,
            "ctx": ctx,
            "stride": stride,
            "eval_tok_s": stats.tokens_scored as f64 / secs.max(1e-9),
        },
        "command": format!("cautreo {}", argv.join(" ")),
        "label": "MEASURED",
    });
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    println!("{text}");
    if let Some(out) = &o.out {
        std::fs::write(
            out,
            format!(
                "{text}
"
            ),
        )
        .map_err(|e| format!("{out}: {e}"))?;
    }
    Ok(())
}

fn fail(msg: &str, code: i32) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(code);
}

fn main() {
    // Hybrid CPU: pin the process to the performance cores before any thread is spawned so every
    // thread (sessions, pool workers, callers) inherits the affinity mask.
    cautreo_kernels::parallel::pin_to_performance_cores();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None => {
            let be = cautreo_kernels::detect();
            println!(
                "cautreo {} | backend: {}",
                env!("CARGO_PKG_VERSION"),
                be.name()
            );
        }
        Some("cpu") => cmd_cpu(),
        Some("synth") => {
            // cautreo synth [arch=llama|qwen2|qwen3] [n_tokens]
            let arch = args.get(1).map(String::as_str).unwrap_or("llama");
            let n = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
            match synth_generate(arch, &[1, 2, 3], n) {
                Ok(ids) => println!("{ids:?}"),
                Err(e) => fail(&e, 1),
            }
        }
        Some("tokenize") => match parse_opts(&args[1..]).and_then(|o| cmd_tokenize(&o)) {
            Ok(()) => {}
            Err(e) => {
                eprintln!("tokenize: {e}");
                std::process::exit(1);
            }
        },
        Some("run") => match parse_opts(&args[1..]).and_then(|o| cmd_run(&o)) {
            Ok(()) => {
                cautreo_models::ffn_probe::write_hist_csv();
                cautreo_models::ffn_probe::write_nskip_json();
            }
            Err(e) => fail(&e, 1),
        },
        Some("parity") => match parse_opts(&args[1..]).and_then(|o| cmd_parity(&o, &args)) {
            Ok(0) => {}
            Ok(code) => {
                eprintln!("parity FAILED: top1_agree < 0.99");
                std::process::exit(code);
            }
            Err(e) => fail(&e, 1),
        },
        Some("ppl") => match parse_opts(&args[1..]).and_then(|o| cmd_ppl(&o, &args)) {
            Ok(()) => {}
            Err(e) => fail(&e, 1),
        },
        Some("membw") => match parse_opts(&args[1..]).and_then(|o| bench::cmd_membw(&o)) {
            Ok(()) => {}
            Err(e) => fail(&e, 1),
        },
        Some("pack") => match (args.get(1), args.get(2)) {
            (Some(i), Some(o)) => match source::pack_gguf(std::path::Path::new(i), std::path::Path::new(o)) {
                Ok(n) => println!("packed {n} tensors -> {o}"),
                Err(e) => fail(&e, 1),
            },
            _ => fail("usage: cautreo pack IN.gguf OUT.gguf", 2),
        },
        Some("chatserve") => match parse_opts(&args[1..]).and_then(|o| cmd_chatserve(&o)) {
            Ok(()) => {}
            Err(e) => fail(&e, 1),
        },
        Some("multi") => match parse_opts(&args[1..]).and_then(|o| cmd_multi(&o)) {
            Ok(()) => cautreo_models::ffn_probe::write_nskip_json(),
            Err(e) => fail(&e, 1),
        },
        Some("q4hidden") => match parse_opts(&args[1..]).and_then(|o| q4hidden::cmd_q4hidden(&o)) {
            Ok(()) => {}
            Err(e) => fail(&e, 1),
        },
        Some("bench") => match parse_opts(&args[1..]).and_then(|o| bench::cmd_bench(&o, &args)) {
            Ok(()) => {}
            Err(e) => fail(&e, 1),
        },
        Some(other) => {
            eprintln!("unknown command `{other}`\n{USAGE}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn synth_generation_is_deterministic_for_every_family() {
        for arch in ["llama", "qwen2", "qwen3"] {
            let a = synth_generate(arch, &[1, 2, 3], 8).unwrap();
            assert_eq!(a.len(), 8);
            assert_eq!(a, synth_generate(arch, &[1, 2, 3], 8).unwrap());
            assert!(a.iter().all(|t| *t < 48));
        }
    }

    #[test]
    fn option_parsing() {
        let o = parse_opts(&s(&[
            "m.gguf",
            "--prompt-ids",
            "1,2,3",
            "-n",
            "4",
            "--threads",
            "2",
        ]))
        .unwrap();
        assert_eq!(o.positional, ["m.gguf"]);
        assert_eq!(o.prompt_ids, Some(vec![1, 2, 3]));
        assert_eq!((o.n, o.threads), (Some(4), 2));
        let p = parse_opts(&s(&[
            "m",
            "--text-file",
            "t.txt",
            "--ctx",
            "256",
            "--max-tokens",
            "1000",
            "--tokenizer",
            "d",
        ]))
        .unwrap();
        assert_eq!(p.text_file.as_deref(), Some("t.txt"));
        assert_eq!(
            (p.ctx, p.stride, p.max_tokens),
            (Some(256), None, Some(1000))
        );
        assert!(parse_opts(&s(&["--bogus"])).is_err());
        assert!(parse_opts(&s(&["-n"])).is_err());
        assert!(parse_opts(&s(&["--prompt-ids", "1,x"])).is_err());
    }

    #[test]
    fn parallel_backend_gives_same_logits() {
        let build = |threads| {
            DecoderModel::load_with_backend(
                SynthModel::build(&SynthSpec::tiny("llama")),
                Box::new(Par {
                    inner: Box::new(cautreo_kernels::scalar::Scalar),
                    threads,
                }),
            )
            .unwrap()
        };
        use cautreo_models::Model;
        let (a, b) = (build(1), build(3));
        let la = a.forward(&[1, 2, 3], a.new_state().as_mut()).unwrap();
        let lb = b.forward(&[1, 2, 3], b.new_state().as_mut()).unwrap();
        assert_eq!(la, lb);
    }

    #[test]
    fn date_is_iso() {
        let d = today();
        assert_eq!(d.len(), 10);
        assert!(d.starts_with("20"));
    }

    #[test]
    fn missing_model_is_an_error() {
        assert!(source::open_source(Path::new("definitely/not/here.gguf")).is_err());
    }
}
