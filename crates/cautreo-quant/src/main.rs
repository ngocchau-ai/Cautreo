//! `cautreo-quant` command line: `cautreo-quant pack <in.gguf|hf_dir> <out.gguf> --target-bpw 3.5 ...`
use cautreo_formats::gguf::GgufFile;
use cautreo_formats::hf::HfDir;
use cautreo_quant::tool::{pack_model, Calib, PackOptions, Sensitivity};
use std::process::ExitCode;

const USAGE: &str = "usage: cautreo-quant pack <in.gguf|hf_dir> <out.gguf> --target-bpw 3.5 \
[--linear-bpw 3.0] [--lo 2] [--hi 4|5|8] [--group 64|128] [--block-rows 32] [--keep-f16 pattern...] \
[--sensitivity weight|act <calib.bin>] [--report out.json]
  An HF directory (config.json + safetensors) is packed directly; the output GGUF has no
  tokenizer, so pass the HF directory to `cautreo ppl --tokenizer <hf_dir>`.";

type Parsed = (String, String, PackOptions, Option<String>);

fn parse(args: &[String]) -> Result<Parsed, String> {
    if args.first().map(String::as_str) != Some("pack") || args.len() < 3 {
        return Err(USAGE.into());
    }
    let (inp, out) = (args[1].clone(), args[2].clone());
    let mut o = PackOptions::default();
    let mut report = None;
    let mut have_target = false;
    let mut i = 3;
    while i < args.len() {
        let flag = args[i].as_str();
        let val = || {
            args.get(i + 1)
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        let num = |s: &String| s.parse::<usize>().map_err(|e| format!("{flag}: {e}"));
        match flag {
            "--target-bpw" => {
                o.target_bpw = val()?.parse().map_err(|e| format!("{flag}: {e}"))?;
                have_target = true;
                i += 2;
            }
            "--linear-bpw" => {
                o.linear_payload_bpw =
                    Some(val()?.parse().map_err(|e| format!("{flag}: {e}"))?);
                i += 2;
            }
            "--lo" => {
                o.lo = num(val()?)? as u8;
                i += 2;
            }
            "--hi" => {
                o.hi = num(val()?)? as u8;
                i += 2;
            }
            "--group" => {
                o.group = num(val()?)?;
                i += 2;
            }
            "--block-rows" => {
                o.block_rows = num(val()?)?;
                i += 2;
            }
            "--report" => {
                report = Some(val()?.clone());
                i += 2;
            }
            "--keep-f16" => {
                i += 1;
                while i < args.len() && !args[i].starts_with("--") {
                    o.keep_f16.push(args[i].clone());
                    i += 1;
                }
            }
            "--sensitivity" => match val()?.as_str() {
                "weight" => {
                    o.sensitivity = Sensitivity::Weight;
                    i += 2;
                }
                "act" => {
                    let path = args
                        .get(i + 2)
                        .ok_or("--sensitivity act needs <calib.bin>")?;
                    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
                    o.sensitivity =
                        Sensitivity::Act(Calib::parse(&bytes).map_err(|e| e.to_string())?);
                    i += 3;
                }
                m => return Err(format!("unknown sensitivity mode {m}")),
            },
            a => return Err(format!("unknown argument {a}\n{USAGE}")),
        }
    }
    if !have_target {
        return Err(format!("--target-bpw is required\n{USAGE}"));
    }
    Ok((inp, out, o, report))
}

fn run(args: &[String]) -> Result<(), String> {
    let (inp, out, opts, report) = parse(args)?;
    let (bytes, rep) = if std::path::Path::new(&inp).is_dir() {
        let src = HfDir::open(&inp).map_err(|e| format!("{inp}: {e}"))?;
        pack_model(&src, &opts)
    } else {
        let src = GgufFile::open(&inp).map_err(|e| format!("{inp}: {e}"))?;
        pack_model(&src, &opts)
    }
    .map_err(|e| e.to_string())?;
    std::fs::write(&out, &bytes).map_err(|e| format!("{out}: {e}"))?;
    if let Some(p) = report {
        let json = serde_json::to_string_pretty(&rep.to_json(&inp, &out, &opts))
            .map_err(|e| e.to_string())?;
        std::fs::write(&p, json).map_err(|e| format!("{p}: {e}"))?;
    }
    println!(
        "packed {} weights into {} tensor bytes: true bpw {:.4} (linear {:.4}), target {}",
        rep.total_weights(),
        rep.total_bytes(),
        rep.true_bpw(),
        rep.linear_bpw(),
        opts.target_bpw
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
