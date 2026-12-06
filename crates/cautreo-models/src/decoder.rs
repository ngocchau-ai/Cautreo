//! Generic pre-norm decoder (RMSNorm, RoPE, GQA, SwiGLU; optional qk-norm, qkv bias, tied
//! embeddings) driven by a `ModelSource`. All matmuls go through `&dyn Backend`.
//!
//! `State` (a contract trait with no methods) cannot be downcast, so the KV cache is not stored
//! in the state object itself. Each model owns a registry `address of state -> KvCache`; the
//! state handed out by `new_state` is a small handle whose heap address is the key (and whose
//! `Drop` frees the entry). `forward` recovers the key from the `&mut dyn State` data pointer.
//! No `unsafe`, no contract change. A foreign or forged state is rejected with an error.
use crate::attention::{attend, rope_heads, AttnShape};
use crate::config::{config_from_source, rope_style_for};
use crate::{Model, ModelConfig, State};
use cautreo_formats::{ModelSource, TensorInfo};
use cautreo_kernels::{dequant_row, Backend};
use cautreo_tensor::WeightView;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const DEFAULT_PREFILL_BATCH: usize = 64;

struct Layer {
    attn_norm: Vec<f32>,
    wq: TensorInfo,
    wk: TensorInfo,
    wv: TensorInfo,
    wo: TensorInfo,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    gate: TensorInfo,
    up: TensorInfo,
    down: TensorInfo,
}

#[derive(Default)]
struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

type Registry = Mutex<HashMap<usize, KvCache>>;

/// Opaque per-sequence handle returned by `DecoderModel::new_state`.
pub struct DecoderState {
    key: usize,
    reg: Arc<Registry>,
}

impl State for DecoderState {}

impl Drop for DecoderState {
    fn drop(&mut self) {
        if let Ok(mut m) = self.reg.lock() {
            m.remove(&self.key);
        }
    }
}

pub struct DecoderModel<S: ModelSource + Send + Sync> {
    src: S,
    cfg: ModelConfig,
    shape: AttnShape,
    be: Box<dyn Backend>,
    embd: TensorInfo,
    out_norm: Vec<f32>,
    output: Option<TensorInfo>,
    layers: Vec<Layer>,
    prefill_batch: usize,
    reg: Arc<Registry>,
}

fn find<'a>(src: &'a dyn ModelSource, name: &str) -> Option<&'a TensorInfo> {
    src.tensors().iter().find(|t| t.name == name)
}

fn load_vec(src: &dyn ModelSource, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let t = find(src, name).ok_or_else(|| format!("missing tensor `{name}`"))?;
    if t.shape.iter().product::<usize>() != n {
        return Err(format!(
            "tensor `{name}` has shape {:?}, want {n} elements",
            t.shape
        ));
    }
    let bytes = src.tensor_bytes(t).map_err(|e| format!("`{name}`: {e}"))?;
    let mut out = vec![0f32; n];
    if t.dtype.bytes_for(n) != Some(bytes.len()) {
        return Err(format!("tensor `{name}` byte length mismatch"));
    }
    dequant_row(t.dtype, bytes, &mut out);
    Ok(out)
}

fn load_mat(
    src: &dyn ModelSource,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<TensorInfo, String> {
    let t = find(src, name).ok_or_else(|| format!("missing tensor `{name}`"))?;
    if t.shape != [rows, cols] {
        return Err(format!(
            "tensor `{name}` has shape {:?}, want [{rows}, {cols}]",
            t.shape
        ));
    }
    let bytes = src.tensor_bytes(t).map_err(|e| format!("`{name}`: {e}"))?;
    WeightView::new(t.dtype, rows, cols, bytes).map_err(|e| format!("`{name}`: {e}"))?;
    Ok(t.clone())
}

impl<S: ModelSource + Send + Sync> DecoderModel<S> {
    /// Entry point for loaders: config from metadata, weights resolved by GGUF tensor names.
    pub fn load(src: S) -> Result<Self, String> {
        Self::load_with_backend(src, cautreo_kernels::detect())
    }

    pub fn load_with_backend(src: S, be: Box<dyn Backend>) -> Result<Self, String> {
        let cfg = config_from_source(&src)?;
        let (d, hd) = (cfg.d_model, cfg.head_dim);
        let (q_dim, kv_dim) = (cfg.n_heads * hd, cfg.n_kv_heads * hd);
        let s: &dyn ModelSource = &src;
        let embd = load_mat(s, "token_embd.weight", cfg.vocab, d)?;
        let output = if cfg.tie_embeddings {
            None
        } else {
            Some(load_mat(s, "output.weight", cfg.vocab, d)?)
        };
        let out_norm = load_vec(s, "output_norm.weight", d)?;
        let opt = |name: &str, n: usize| -> Result<Option<Vec<f32>>, String> {
            if find(s, name).is_some() {
                load_vec(s, name, n).map(Some)
            } else {
                Ok(None)
            }
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = |x: &str| format!("blk.{l}.{x}");
            layers.push(Layer {
                attn_norm: load_vec(s, &p("attn_norm.weight"), d)?,
                wq: load_mat(s, &p("attn_q.weight"), q_dim, d)?,
                wk: load_mat(s, &p("attn_k.weight"), kv_dim, d)?,
                wv: load_mat(s, &p("attn_v.weight"), kv_dim, d)?,
                wo: load_mat(s, &p("attn_output.weight"), d, q_dim)?,
                bq: opt(&p("attn_q.bias"), q_dim)?,
                bk: opt(&p("attn_k.bias"), kv_dim)?,
                bv: opt(&p("attn_v.bias"), kv_dim)?,
                q_norm: if cfg.qk_norm {
                    Some(load_vec(s, &p("attn_q_norm.weight"), hd)?)
                } else {
                    None
                },
                k_norm: if cfg.qk_norm {
                    Some(load_vec(s, &p("attn_k_norm.weight"), hd)?)
                } else {
                    None
                },
                ffn_norm: load_vec(s, &p("ffn_norm.weight"), d)?,
                gate: load_mat(s, &p("ffn_gate.weight"), cfg.ffn_dim, d)?,
                up: load_mat(s, &p("ffn_up.weight"), cfg.ffn_dim, d)?,
                down: load_mat(s, &p("ffn_down.weight"), d, cfg.ffn_dim)?,
            });
        }
        let shape = AttnShape {
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: hd,
            rope_theta: cfg.rope_theta,
            rope_style: rope_style_for(&cfg.arch),
        };
        Ok(Self {
            src,
            cfg,
            shape,
            be,
            embd,
            out_norm,
            output,
            layers,
            prefill_batch: DEFAULT_PREFILL_BATCH,
            reg: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    /// Number of prompt tokens processed together per layer sweep (>= 1).
    pub fn with_prefill_batch(mut self, n: usize) -> Self {
        self.prefill_batch = n.max(1);
        self
    }

    pub fn source(&self) -> &S {
        &self.src
    }

    /// Number of positions already held in `state`'s KV cache, or `None` for a foreign state.
    pub fn state_len(&self, state: &dyn State) -> Option<usize> {
        let key = state as *const dyn State as *const () as usize;
        self.reg.lock().ok()?.get(&key).map(|c| c.len)
    }

    fn mv(&self, t: &TensorInfo, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        let bytes = self
            .src
            .tensor_bytes(t)
            .map_err(|e| format!("`{}`: {e}", t.name))?;
        let w = WeightView::new(t.dtype, t.shape[0], t.shape[1], bytes)
            .map_err(|e| format!("`{}`: {e}", t.name))?;
        self.be.matvec(&w, x, y);
        Ok(())
    }

    fn head_norm(&self, x: &mut [f32], w: &[f32]) {
        let mut out = vec![0f32; self.cfg.head_dim];
        for h in x.chunks_exact_mut(self.cfg.head_dim) {
            self.be.rmsnorm(h, w, self.cfg.norm_eps, &mut out);
            h.copy_from_slice(&out);
        }
    }

    /// Runs one chunk of tokens through all layers (layer-major), extending the KV cache.
    fn run_chunk(&self, toks: &[u32], cache: &mut KvCache) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        let (d, n) = (c.d_model, toks.len());
        let (q_dim, kv_dim) = (self.shape.q_dim(), self.shape.kv_dim());
        let p0 = cache.len;
        let emb_bytes = self
            .src
            .tensor_bytes(&self.embd)
            .map_err(|e| format!("token_embd.weight: {e}"))?;
        let emb = WeightView::new(self.embd.dtype, c.vocab, d, emb_bytes)
            .map_err(|e| format!("token_embd.weight: {e}"))?;
        let mut x = vec![0f32; n * d];
        for (t, tok) in toks.iter().enumerate() {
            dequant_row(
                emb.dtype,
                emb.row(*tok as usize),
                &mut x[t * d..(t + 1) * d],
            );
        }
        let (mut h, mut q, mut k, mut v) = (
            vec![0f32; d],
            vec![0f32; q_dim],
            vec![0f32; kv_dim],
            vec![0f32; kv_dim],
        );
        let (mut ctx, mut o) = (vec![0f32; q_dim], vec![0f32; d]);
        let (mut g, mut u, mut f) = (vec![0f32; c.ffn_dim], vec![0f32; c.ffn_dim], vec![0f32; d]);
        for (li, l) in self.layers.iter().enumerate() {
            for t in 0..n {
                let pos = p0 + t;
                let xt = &mut x[t * d..(t + 1) * d];
                self.be.rmsnorm(xt, &l.attn_norm, c.norm_eps, &mut h);
                self.mv(&l.wq, &h, &mut q)?;
                self.mv(&l.wk, &h, &mut k)?;
                self.mv(&l.wv, &h, &mut v)?;
                for (buf, bias) in [(&mut q, &l.bq), (&mut k, &l.bk), (&mut v, &l.bv)] {
                    if let Some(b) = bias {
                        buf.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                    }
                }
                if let (Some(qn), Some(kn)) = (&l.q_norm, &l.k_norm) {
                    self.head_norm(&mut q, qn);
                    self.head_norm(&mut k, kn);
                }
                rope_heads(self.be.as_ref(), &self.shape, &mut q, c.n_heads, pos);
                rope_heads(self.be.as_ref(), &self.shape, &mut k, c.n_kv_heads, pos);
                cache.k[li].extend_from_slice(&k);
                cache.v[li].extend_from_slice(&v);
                attend(
                    self.be.as_ref(),
                    &self.shape,
                    &q,
                    &cache.k[li],
                    &cache.v[li],
                    pos + 1,
                    &mut ctx,
                );
                self.mv(&l.wo, &ctx, &mut o)?;
                xt.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

                self.be.rmsnorm(xt, &l.ffn_norm, c.norm_eps, &mut h);
                self.mv(&l.gate, &h, &mut g)?;
                self.mv(&l.up, &h, &mut u)?;
                self.be.silu_mul(&mut g, &u);
                self.mv(&l.down, &g, &mut f)?;
                xt.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
            }
        }
        cache.len += n;
        Ok(x[(n - 1) * d..].to_vec())
    }

    fn logits(&self, last: &[f32]) -> Result<Vec<f32>, String> {
        let mut h = vec![0f32; self.cfg.d_model];
        self.be
            .rmsnorm(last, &self.out_norm, self.cfg.norm_eps, &mut h);
        let mut out = vec![0f32; self.cfg.vocab];
        self.mv(self.output.as_ref().unwrap_or(&self.embd), &h, &mut out)?;
        Ok(out)
    }

    fn run(&self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>, String> {
        let mut last = Vec::new();
        for chunk in tokens.chunks(self.prefill_batch) {
            last = self.run_chunk(chunk, cache)?;
        }
        self.logits(&last)
    }
}

impl<S: ModelSource + Send + Sync> Model for DecoderModel<S> {
    fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn new_state(&self) -> Box<dyn State> {
        let mut st = Box::new(DecoderState {
            key: 0,
            reg: self.reg.clone(),
        });
        st.key = &*st as *const DecoderState as usize;
        let cache = KvCache {
            k: vec![Vec::new(); self.cfg.n_layers],
            v: vec![Vec::new(); self.cfg.n_layers],
            len: 0,
        };
        if let Ok(mut m) = self.reg.lock() {
            m.insert(st.key, cache);
        }
        st
    }

    fn forward(&self, tokens: &[u32], state: &mut dyn State) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("forward called with no tokens".into());
        }
        let key = state as *const dyn State as *const () as usize;
        let mut cache = {
            let mut m = self.reg.lock().map_err(|_| "state registry poisoned")?;
            m.remove(&key)
                .ok_or("state does not belong to this model (use Model::new_state)")?
        };
        let old_len = cache.len;
        let res = if let Some(bad) = tokens.iter().find(|t| **t as usize >= self.cfg.vocab) {
            Err(format!("token {bad} out of vocab {}", self.cfg.vocab))
        } else if old_len + tokens.len() > self.cfg.max_ctx {
            Err(format!(
                "context overflow: {} cached + {} new > max {}",
                old_len,
                tokens.len(),
                self.cfg.max_ctx
            ))
        } else {
            self.run(tokens, &mut cache)
        };
        if res.is_err() {
            // Roll the cache back to the last consistent position.
            cache.len = old_len;
            let kvd = self.shape.kv_dim();
            for l in 0..self.cfg.n_layers {
                cache.k[l].truncate(old_len * kvd);
                cache.v[l].truncate(old_len * kvd);
            }
        }
        if let Ok(mut m) = self.reg.lock() {
            m.insert(key, cache);
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{SynthModel, SynthSpec};
    use cautreo_tensor::DType;

    fn model(arch: &str, mutate: impl Fn(&mut SynthSpec)) -> DecoderModel<SynthModel> {
        let mut spec = SynthSpec::tiny(arch);
        mutate(&mut spec);
        DecoderModel::load(SynthModel::build(&spec)).unwrap()
    }

    fn rel_err(a: &[f32], b: &[f32]) -> f32 {
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .fold(
                (0, f32::MIN),
                |b, (i, x)| if *x > b.1 { (i, *x) } else { b },
            )
            .0
    }

    const PROMPT: [u32; 9] = [3, 17, 5, 5, 40, 1, 22, 9, 30];

    /// Incremental decode with KV cache == full-sequence recompute, for every prefix.
    fn incremental_matches_recompute(m: &DecoderModel<SynthModel>) {
        let mut inc = m.new_state();
        for (i, t) in PROMPT.iter().enumerate() {
            let a = m.forward(&[*t], inc.as_mut()).unwrap();
            let mut fresh = m.new_state();
            let b = m.forward(&PROMPT[..=i], fresh.as_mut()).unwrap();
            let e = rel_err(&a, &b);
            assert!(e <= 1e-5, "prefix {i}: rel err {e}");
            assert_eq!(a.len(), m.config().vocab);
        }
        assert_eq!(m.state_len(inc.as_ref()), Some(PROMPT.len()));
    }

    #[test]
    fn llama_incremental_equals_recompute() {
        incremental_matches_recompute(&model("llama", |_| {}));
    }

    #[test]
    fn qwen2_bias_incremental() {
        incremental_matches_recompute(&model("qwen2", |_| {}));
    }

    #[test]
    fn qwen3_qk_norm_incremental() {
        let m = model("qwen3", |_| {});
        assert!(m.config().qk_norm);
        incremental_matches_recompute(&m);
    }

    #[test]
    fn tied_embeddings_work() {
        let m = model("llama", |s| s.tie_embeddings = true);
        assert!(m.config().tie_embeddings);
        incremental_matches_recompute(&m);
    }

    #[test]
    fn logits_are_finite_and_sensitive_to_input() {
        let m = model("llama", |_| {});
        let a = m.forward(&[1, 2, 3], m.new_state().as_mut()).unwrap();
        let b = m.forward(&[1, 2, 4], m.new_state().as_mut()).unwrap();
        assert!(a.iter().all(|v| v.is_finite()));
        assert!(rel_err(&a, &b) > 1e-3);
    }

    #[test]
    fn quantised_weights_match_dequantised_twin() {
        for dt in [DType::F16, DType::BF16, DType::Q8_0] {
            let mut spec = SynthSpec::tiny("llama");
            spec.dtype = dt;
            let src = SynthModel::build(&spec);
            let twin = DecoderModel::load(src.dequantized_f32()).unwrap();
            let m = DecoderModel::load(src).unwrap();
            let a = m.forward(&PROMPT, m.new_state().as_mut()).unwrap();
            let b = twin.forward(&PROMPT, twin.new_state().as_mut()).unwrap();
            assert!(rel_err(&a, &b) <= 1e-5, "{dt:?}");
        }
    }

    #[test]
    fn greedy_generation_is_deterministic() {
        let m = model("llama", |_| {});
        let run = || {
            let mut st = m.new_state();
            let mut logits = m.forward(&[1, 2, 3], st.as_mut()).unwrap();
            let mut out = Vec::new();
            for _ in 0..12 {
                let t = argmax(&logits) as u32;
                out.push(t);
                logits = m.forward(&[t], st.as_mut()).unwrap();
            }
            out
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn errors_and_rollback() {
        let m = model("llama", |s| s.max_ctx = 6);
        let mut st = m.new_state();
        assert!(m.forward(&[], st.as_mut()).is_err());
        assert!(m.forward(&[48], st.as_mut()).unwrap_err().contains("vocab"));
        let before = m.forward(&[1, 2, 3], st.as_mut()).unwrap();
        assert!(m
            .forward(&[1, 2, 3, 4], st.as_mut())
            .unwrap_err()
            .contains("overflow"));
        assert_eq!(m.state_len(st.as_ref()), Some(3));
        // State still usable and consistent after the failed call.
        let after = m.forward(&[4], st.as_mut()).unwrap();
        let mut fresh = m.new_state();
        let want = m.forward(&[1, 2, 3, 4], fresh.as_mut()).unwrap();
        assert!(rel_err(&after, &want) <= 1e-5);
        assert!(before.len() == after.len());
        // A state from another model instance is refused.
        let other = model("llama", |_| {});
        let mut foreign = other.new_state();
        assert!(m.forward(&[1], foreign.as_mut()).is_err());
    }

    #[test]
    fn state_drop_frees_cache() {
        let m = model("llama", |_| {});
        {
            let mut st = m.new_state();
            m.forward(&[1], st.as_mut()).unwrap();
            assert_eq!(m.reg.lock().unwrap().len(), 1);
        }
        assert!(m.reg.lock().unwrap().is_empty());
    }

    #[test]
    fn missing_tensor_is_reported() {
        // Metadata claims 4 layers, tensors only exist for 2.
        let mut lie = SynthModel::build(&SynthSpec::tiny("qwen3"));
        lie.set_meta("qwen3.block_count", cautreo_formats::MetaValue::Int(4));
        let e = DecoderModel::load(lie).err().unwrap();
        assert!(e.contains("blk.2"), "{e}");
    }

    #[test]
    fn batched_prefill_equals_token_by_token() {
        for arch in ["llama", "qwen3"] {
            let spec = SynthSpec::tiny(arch);
            let one = DecoderModel::load(SynthModel::build(&spec))
                .unwrap()
                .with_prefill_batch(1);
            let want = one.forward(&PROMPT, one.new_state().as_mut()).unwrap();
            for b in [2, 4, 9, 64] {
                let m = DecoderModel::load(SynthModel::build(&spec))
                    .unwrap()
                    .with_prefill_batch(b);
                let got = m.forward(&PROMPT, m.new_state().as_mut()).unwrap();
                assert!(rel_err(&got, &want) <= 1e-5, "{arch} batch {b}");
                // Prefill in two calls then decode continues identically.
                let mut st = m.new_state();
                m.forward(&PROMPT[..5], st.as_mut()).unwrap();
                let split = m.forward(&PROMPT[5..], st.as_mut()).unwrap();
                assert!(rel_err(&split, &want) <= 1e-5);
            }
        }
    }
}
