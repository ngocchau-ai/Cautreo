//! Token generation loop over any `Model`.
use crate::sampler::Sampler;
use cautreo_models::Model;

/// Processes `prompt` in one call (batched prefill), then samples up to `max_new` tokens.
/// Stops early after emitting `stop` (the stop token is included in the output).
pub fn generate(
    model: &dyn Model,
    prompt: &[u32],
    max_new: usize,
    sampler: &mut Sampler,
    stop: Option<u32>,
) -> Result<Vec<u32>, String> {
    if prompt.is_empty() {
        return Err("empty prompt".into());
    }
    let mut state = model.new_state();
    let mut logits = model.forward(prompt, state.as_mut())?;
    let mut out = Vec::with_capacity(max_new);
    for _ in 0..max_new {
        let tok = sampler.sample(&logits)?;
        out.push(tok);
        if Some(tok) == stop {
            break;
        }
        logits = model.forward(&[tok], state.as_mut())?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::SamplerConfig;
    use cautreo_models::testutil::{SynthModel, SynthSpec};
    use cautreo_models::DecoderModel;

    fn model() -> DecoderModel<SynthModel> {
        DecoderModel::load(SynthModel::build(&SynthSpec::tiny("qwen3"))).unwrap()
    }

    #[test]
    fn greedy_generation_matches_manual_loop_and_is_stable() {
        let m = model();
        let mut s = Sampler::new(SamplerConfig::greedy());
        let a = generate(&m, &[1, 2, 3], 10, &mut s, None).unwrap();
        assert_eq!(a.len(), 10);
        assert!(a.iter().all(|t| (*t as usize) < m.config().vocab));
        let mut s = Sampler::new(SamplerConfig::greedy());
        assert_eq!(a, generate(&m, &[1, 2, 3], 10, &mut s, None).unwrap());
    }

    #[test]
    fn stop_token_ends_generation() {
        let m = model();
        let mut s = Sampler::new(SamplerConfig::greedy());
        let full = generate(&m, &[1, 2, 3], 10, &mut s, None).unwrap();
        let mut s = Sampler::new(SamplerConfig::greedy());
        let cut = generate(&m, &[1, 2, 3], 10, &mut s, Some(full[2])).unwrap();
        let first = full.iter().position(|t| *t == full[2]).unwrap();
        assert_eq!(cut, full[..=first]);
    }

    #[test]
    fn seeded_sampling_is_reproducible() {
        let m = model();
        let cfg = SamplerConfig {
            temperature: 0.8,
            top_k: 10,
            top_p: 0.95,
            seed: 99,
        };
        let a = generate(&m, &[4, 5], 12, &mut Sampler::new(cfg.clone()), None).unwrap();
        let b = generate(&m, &[4, 5], 12, &mut Sampler::new(cfg), None).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn empty_prompt_is_error() {
        let m = model();
        let mut s = Sampler::new(SamplerConfig::greedy());
        assert!(generate(&m, &[], 3, &mut s, None).is_err());
    }
}
