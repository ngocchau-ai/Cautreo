mod bench;
mod parity;
mod ppl;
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
  cautreo bench <model.gguf|hf_dir|synth[:arch]> [--threads T] [-n 128] [--prompt-len 32]
                [--out file.json] [--runner-kind cloud|workstation|local-dev]
                [--mem-bw GB/s] [--mb 512]";

/// Wraps a backend so `matvec` runs row-parallel on `threads` OS threads.
struct Par {
    inner: Box<dyn Backend>,
    threads: usize,
}

impl Backend for Par {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn matvec(&self, w: &WeightView<'_>, x: &[f32], y: &mut [f32]) {
        matvec_parallel(self.inner.as_ref(), w, x, y, self.threads);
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

fn cmd_cpu() {
    let be = cautreo_kernels::detect();
    println!("arch: {}", std::env::consts::ARCH);
    println!("cpu: {}", cpu_name());
    println!("features: {}", cpu_features().join(" "));
    println!("backend: {}", be.name());
    // CI guard: when CAUTREO_BACKEND forces a backend, the chosen one must match, otherwise the
    // forced path was silently not exercised (unsupported CPU or typo).
    if let Err(m) =
        check_backend_override(std::env::var("CAUTREO_BACKEND").ok().as_deref(), be.name())
    {
        eprintln!("error: {m}");
        std::process::exit(1);
    }
}

fn check_backend_override(forced: Option<&str>, chosen: &str) -> Result<(), String> {
    match forced {
        Some(f) if !f.is_empty() && f != chosen => Err(format!(
            "CAUTREO_BACKEND={f} but chosen backend is `{chosen}` (override not honoured)"
        )),
        _ => Ok(()),
    }
}

fn cmd_run(o: &Opts) -> Result<(), String> {
    let path = o.positional.first().ok_or("run: missing model path")?;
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
        Some("run") => match parse_opts(&args[1..]).and_then(|o| cmd_run(&o)) {
            Ok(()) => {}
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

#[cfg(test)]
mod override_tests {
    use super::check_backend_override;

    #[test]
    fn override_must_match_chosen_backend() {
        assert!(check_backend_override(None, "avx2").is_ok());
        assert!(check_backend_override(Some(""), "avx2").is_ok());
        assert!(check_backend_override(Some("avx2"), "avx2").is_ok());
        assert!(check_backend_override(Some("avx512"), "avx2").is_err());
    }
}
