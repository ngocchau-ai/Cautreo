//! `cautreo-desktop [--model <gguf|dir>] [--models-dir <folder>] [--synth] [--port N] [--no-open]`
use cautreo_desktop::{start, Options};
use std::path::PathBuf;

const USAGE: &str = "usage: cautreo-desktop [--model <file.gguf|hf_dir>] [--models-dir <folder>] [--synth] [--bind IP] [--port N] [--token-file <path>] [--no-open]\n\
  --model       load this model at start\n\
  --models-dir  folder scanned for *.gguf files and Hugging Face directories (picker)\n\
  --synth       offer synthetic random-weight demo models\n\
  --bind        bind IP address (default: 127.0.0.1)\n\
  --port        listen port (default: random free port)\n\
  --token-file  file containing API auth token (Bearer header, ?token=, or cookie)\n\
  --no-open     do not open the browser (CI, headless)\n\
  --ram-limit   RAM budget for model weights, e.g. 6G (`none` = no limit); also settable in the app\n\
  --kv-dir      directory for sparse SSD-backed KV cache files (enables 8K-16K context)";

fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        open_browser: true,
        ..Options::default()
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = |name: &str| it.next().cloned().ok_or(format!("{name} needs a value"));
        match a.as_str() {
            "--model" => o.model = Some(PathBuf::from(val("--model")?)),
            "--models-dir" => o.models_dir = Some(PathBuf::from(val("--models-dir")?)),
            "--bind" => o.bind = Some(val("--bind")?),
            "--token-file" => o.token_file = Some(PathBuf::from(val("--token-file")?)),
            "--port" => {
                o.port = val("--port")?
                    .parse()
                    .map_err(|_| "--port must be 0..65535".to_string())?
            }
            "--synth" => o.synth = true,
            "--no-open" => o.open_browser = false,
            "--ram-limit" => {
                let v = val("--ram-limit")?;
                o.ram_limit = Some(
                    cautreo_models::residency::parse_size(&v)
                        .ok_or(format!("--ram-limit: `{v}` is not a size (e.g. 6G, 512M, none)"))?,
                );
            }
            "--kv-dir" => o.kv_dir = Some(PathBuf::from(val("--kv-dir")?)),
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    Ok(o)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opts = match parse(&args) {
        Ok(o) => o,
        Err(m) => {
            if !m.is_empty() {
                eprintln!("error: {m}");
            }
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    match start(&opts) {
        Ok(d) => {
            eprintln!("cautreo-desktop: {}  (Ctrl-C to quit)", d.url);
            loop {
                std::thread::park();
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_flags() {
        let o = parse(&a(&["--synth", "--no-open", "--port", "8123", "--kv-dir", "/tmp/kv"])).unwrap();
        assert!(o.synth && !o.open_browser && o.port == 8123);
        assert_eq!(o.kv_dir, Some(PathBuf::from("/tmp/kv")));
        assert!(parse(&a(&["--port"])).is_err());
        assert!(parse(&a(&["--kv-dir"])).is_err());
        assert!(parse(&a(&["--bogus"])).is_err());
    }
}
