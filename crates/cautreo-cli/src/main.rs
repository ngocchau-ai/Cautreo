use cautreo_models::testutil::{SynthModel, SynthSpec};
use cautreo_models::DecoderModel;
use cautreo_runtime::{generate, Sampler, SamplerConfig};

/// Walking skeleton: builds a synthetic random-weight model in-process (scalar F32 path through
/// the `Backend` trait), prefills a prompt and greedily generates token ids.
/// Real GGUF loading plugs in at `DecoderModel::load(<ModelSource>)` once WS1 lands.
fn synth_generate(arch: &str, prompt: &[u32], n: usize) -> Result<Vec<u32>, String> {
    let model = DecoderModel::load_with_backend(
        SynthModel::build(&SynthSpec::tiny(arch)),
        Box::new(cautreo_kernels::scalar::Scalar),
    )?;
    let mut sampler = Sampler::new(SamplerConfig::greedy());
    generate(&model, prompt, n, &mut sampler, None)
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
        Some("synth") => {
            // cautreo synth [arch=llama|qwen2|qwen3] [n_tokens]
            let arch = args.get(1).map(String::as_str).unwrap_or("llama");
            let n = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
            match synth_generate(arch, &[1, 2, 3], n) {
                Ok(ids) => println!("{ids:?}"),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some(other) => {
            eprintln!("unknown command `{other}` (try: synth)");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synth_generation_is_deterministic_for_every_family() {
        for arch in ["llama", "qwen2", "qwen3"] {
            let a = synth_generate(arch, &[1, 2, 3], 8).unwrap();
            assert_eq!(a.len(), 8);
            assert_eq!(a, synth_generate(arch, &[1, 2, 3], 8).unwrap());
            assert!(a.iter().all(|t| *t < 48));
        }
    }
}
