//! In-memory `ModelSource` that synthesises a random-weight tiny decoder with GGUF-style
//! tensor names and metadata. Deterministic from a seed. Used by tests and the CLI skeleton.
use cautreo_formats::{MetaValue, ModelSource, TensorInfo};
use cautreo_kernels::dequant_row;
use cautreo_tensor::{f16_to_f32, f32_to_f16, DType};
use std::collections::HashMap;

/// SplitMix64: tiny deterministic PRNG, no dependencies.
pub struct SplitMix(pub u64);

impl SplitMix {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Roughly unit-variance symmetric noise.
    pub fn noise(&mut self) -> f32 {
        (self.next_f32() * 2.0 - 1.0) * 1.732_050_8
    }
}

/// Shape of the synthetic model.
#[derive(Clone, Debug)]
pub struct SynthSpec {
    /// GGUF `general.architecture`: "llama", "qwen2" or "qwen3".
    pub arch: String,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub vocab: usize,
    pub max_ctx: usize,
    pub qk_norm: bool,
    pub tie_embeddings: bool,
    /// Add q/k/v biases (Qwen2 style).
    pub qkv_bias: bool,
    /// Storage type of the 2-D weights (norms and biases stay F32).
    pub dtype: DType,
    pub seed: u64,
    /// `<arch>.attention.sliding_window`.
    pub sliding_window: Option<usize>,
    /// HF-style `layer_types` ("full_attention" | "sliding_attention" | "linear_attention"),
    /// one per layer. Linear layers get Gated DeltaNet tensors ([`SYNTH_LINEAR`] dims).
    pub layer_types: Option<Vec<String>>,
    /// Qwen3.5 attention output gate: `attn_q.weight` has `2 * q_dim` rows ([q, gate] per head).
    pub output_gate: bool,
}

/// Linear-attention dims of synthetic hybrid models: (k heads, v heads, d_k, d_v, conv kernel).
pub const SYNTH_LINEAR: (usize, usize, usize, usize, usize) = (2, 4, 4, 6, 4);

impl SynthSpec {
    /// Tiny model: 2 layers, GQA with 4 q heads / 2 kv heads.
    pub fn tiny(arch: &str) -> Self {
        Self {
            arch: arch.to_string(),
            n_layers: 2,
            d_model: 32,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            ffn_dim: 64,
            vocab: 48,
            max_ctx: 64,
            qk_norm: arch == "qwen3",
            tie_embeddings: false,
            qkv_bias: arch == "qwen2",
            dtype: DType::F32,
            seed: 7,
            sliding_window: None,
            layer_types: None,
            output_gate: false,
        }
    }
}

struct Raw {
    name: String,
    shape: Vec<usize>,
    vals: Vec<f32>,
    /// Quantise to the spec dtype (2-D weights) or keep F32 (norms, biases).
    quant: bool,
}

/// Owns tensor bytes + metadata.
pub struct SynthModel {
    infos: Vec<TensorInfo>,
    data: Vec<u8>,
    meta: HashMap<String, MetaValue>,
    sha: String,
}

fn encode(dtype: DType, vals: &[f32], out: &mut Vec<u8>) {
    match dtype {
        DType::F32 => out.extend(vals.iter().flat_map(|v| v.to_le_bytes())),
        DType::F16 => out.extend(vals.iter().flat_map(|v| f32_to_f16(*v).to_le_bytes())),
        DType::BF16 => out.extend(
            vals.iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()),
        ),
        DType::Q8_0 => {
            for blk in vals.chunks(32) {
                let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                let h = f32_to_f16(amax / 127.0);
                let d = f16_to_f32(h);
                out.extend_from_slice(&h.to_le_bytes());
                for v in blk {
                    let q = if d == 0.0 { 0.0 } else { (v / d).round() };
                    out.push(q.clamp(-127.0, 127.0) as i8 as u8);
                }
            }
        }
        _ => {
            panic!("synthetic fixture does not encode {dtype:?}")
        }
    }
}

/// Mixture-of-experts FFN layout for [`SynthModel::build_moe`] (every layer is MoE).
#[derive(Clone, Debug)]
pub struct SynthMoe {
    pub n_experts: usize,
    pub top_k: usize,
    pub expert_ffn_dim: usize,
    /// Hidden width of the fused shared expert(s); 0 = no shared expert.
    pub shared_dim: usize,
    /// Shared expert has a sigmoid gate (`ffn_gate_inp_shexp`).
    pub shared_gate: bool,
    pub norm_topk_prob: bool,
}

impl SynthMoe {
    /// 8 experts, top-2, one shared expert with sigmoid gate, renormalised top-k.
    pub fn tiny() -> Self {
        Self {
            n_experts: 8,
            top_k: 2,
            expert_ffn_dim: 16,
            shared_dim: 16,
            shared_gate: true,
            norm_topk_prob: true,
        }
    }
}

impl SynthModel {
    pub fn build(spec: &SynthSpec) -> Self {
        Self::build_with(spec, None)
    }

    /// Like [`SynthModel::build`] but every FFN is a mixture of experts (GGUF llama.cpp names).
    pub fn build_moe(spec: &SynthSpec, moe: &SynthMoe) -> Self {
        Self::build_with(spec, Some(moe))
    }

    fn build_with(spec: &SynthSpec, moe: Option<&SynthMoe>) -> Self {
        let mut rng = SplitMix(spec.seed);
        let q_dim = spec.n_heads * spec.head_dim;
        let kv_dim = spec.n_kv_heads * spec.head_dim;
        let mut raws: Vec<Raw> = Vec::new();
        let mat = |name: String, rows: usize, cols: usize, rng: &mut SplitMix| {
            let s = 1.0 / (cols as f32).sqrt();
            Raw {
                name,
                shape: vec![rows, cols],
                vals: (0..rows * cols).map(|_| rng.noise() * s).collect(),
                quant: true,
            }
        };
        let vec1 = |name: String, n: usize, base: f32, rng: &mut SplitMix| Raw {
            name,
            shape: vec![n],
            vals: (0..n).map(|_| base + 0.1 * rng.noise()).collect(),
            quant: false,
        };
        raws.push(mat(
            "token_embd.weight".into(),
            spec.vocab,
            spec.d_model,
            &mut rng,
        ));
        for l in 0..spec.n_layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            raws.push(vec1(p("attn_norm.weight"), spec.d_model, 1.0, &mut rng));
            let linear = spec
                .layer_types
                .as_ref()
                .is_some_and(|t| t[l] == "linear_attention");
            if linear {
                let (nk, nv, dk, dv, ks) = SYNTH_LINEAR;
                let (kd, vd) = (nk * dk, nv * dv);
                raws.push(mat(
                    p("attn_qkv.weight"),
                    2 * kd + vd,
                    spec.d_model,
                    &mut rng,
                ));
                raws.push(mat(p("attn_gate.weight"), vd, spec.d_model, &mut rng));
                raws.push(mat(p("ssm_alpha.weight"), nv, spec.d_model, &mut rng));
                raws.push(mat(p("ssm_beta.weight"), nv, spec.d_model, &mut rng));
                let mut conv = mat(p("ssm_conv1d.weight"), 2 * kd + vd, ks, &mut rng);
                conv.quant = false;
                raws.push(conv);
                let mut a = vec1(p("ssm_a"), nv, 0.0, &mut rng);
                a.vals.iter_mut().for_each(|v| *v = -(0.3 + v.abs() * 4.0));
                raws.push(a);
                raws.push(vec1(p("ssm_dt.bias"), nv, 0.0, &mut rng));
                raws.push(vec1(p("ssm_norm.weight"), dv, 1.0, &mut rng));
                raws.push(mat(p("ssm_out.weight"), spec.d_model, vd, &mut rng));
            } else {
                let q_rows = if spec.output_gate { 2 * q_dim } else { q_dim };
                raws.push(mat(p("attn_q.weight"), q_rows, spec.d_model, &mut rng));
                raws.push(mat(p("attn_k.weight"), kv_dim, spec.d_model, &mut rng));
                raws.push(mat(p("attn_v.weight"), kv_dim, spec.d_model, &mut rng));
                raws.push(mat(p("attn_output.weight"), spec.d_model, q_dim, &mut rng));
            }
            if spec.qkv_bias && !linear {
                raws.push(vec1(p("attn_q.bias"), if spec.output_gate { 2 * q_dim } else { q_dim }, 0.0, &mut rng));
                raws.push(vec1(p("attn_k.bias"), kv_dim, 0.0, &mut rng));
                raws.push(vec1(p("attn_v.bias"), kv_dim, 0.0, &mut rng));
            }
            if spec.qk_norm && !linear {
                raws.push(vec1(p("attn_q_norm.weight"), spec.head_dim, 1.0, &mut rng));
                raws.push(vec1(p("attn_k_norm.weight"), spec.head_dim, 1.0, &mut rng));
            }
            raws.push(vec1(p("ffn_norm.weight"), spec.d_model, 1.0, &mut rng));
            if let Some(m) = moe {
                let (d, e, f) = (spec.d_model, m.n_experts, m.expert_ffn_dim);
                raws.push(mat(p("ffn_gate_inp.weight"), e, d, &mut rng));
                let mut stacked = |name: String, rows: usize, cols: usize, rng: &mut SplitMix| {
                    let mut r = mat(name, e * rows, cols, rng);
                    r.shape = vec![e, rows, cols];
                    raws.push(r);
                };
                stacked(p("ffn_gate_exps.weight"), f, d, &mut rng);
                stacked(p("ffn_up_exps.weight"), f, d, &mut rng);
                stacked(p("ffn_down_exps.weight"), d, f, &mut rng);
                if m.shared_dim > 0 {
                    raws.push(mat(p("ffn_gate_shexp.weight"), m.shared_dim, d, &mut rng));
                    raws.push(mat(p("ffn_up_shexp.weight"), m.shared_dim, d, &mut rng));
                    raws.push(mat(p("ffn_down_shexp.weight"), d, m.shared_dim, &mut rng));
                    if m.shared_gate {
                        raws.push(mat(p("ffn_gate_inp_shexp.weight"), 1, d, &mut rng));
                    }
                }
            } else {
                raws.push(mat(
                    p("ffn_gate.weight"),
                    spec.ffn_dim,
                    spec.d_model,
                    &mut rng,
                ));
                raws.push(mat(
                    p("ffn_up.weight"),
                    spec.ffn_dim,
                    spec.d_model,
                    &mut rng,
                ));
                raws.push(mat(
                    p("ffn_down.weight"),
                    spec.d_model,
                    spec.ffn_dim,
                    &mut rng,
                ));
            }
        }
        raws.push(vec1(
            "output_norm.weight".into(),
            spec.d_model,
            1.0,
            &mut rng,
        ));
        if !spec.tie_embeddings {
            raws.push(mat(
                "output.weight".into(),
                spec.vocab,
                spec.d_model,
                &mut rng,
            ));
        }
        let a = &spec.arch;
        let mut meta = HashMap::new();
        let i = |v: usize| MetaValue::Int(v as i64);
        meta.insert("general.architecture".into(), MetaValue::Str(a.clone()));
        meta.insert(format!("{a}.block_count"), i(spec.n_layers));
        meta.insert(format!("{a}.embedding_length"), i(spec.d_model));
        meta.insert(format!("{a}.attention.head_count"), i(spec.n_heads));
        meta.insert(format!("{a}.attention.head_count_kv"), i(spec.n_kv_heads));
        meta.insert(format!("{a}.attention.key_length"), i(spec.head_dim));
        meta.insert(format!("{a}.feed_forward_length"), i(spec.ffn_dim));
        meta.insert(format!("{a}.context_length"), i(spec.max_ctx));
        meta.insert(format!("{a}.rope.freq_base"), MetaValue::Float(10000.0));
        meta.insert(
            format!("{a}.attention.layer_norm_rms_epsilon"),
            MetaValue::Float(1e-5),
        );
        if let Some(m) = moe {
            meta.insert(format!("{a}.expert_count"), i(m.n_experts));
            meta.insert(format!("{a}.expert_used_count"), i(m.top_k));
            meta.insert(
                format!("{a}.expert_feed_forward_length"),
                i(m.expert_ffn_dim),
            );
            meta.insert(
                format!("{a}.expert_shared_count"),
                i(usize::from(m.shared_dim > 0)),
            );
            meta.insert(
                format!("{a}.expert_weights_norm"),
                MetaValue::Bool(m.norm_topk_prob),
            );
        }
        if spec.output_gate {
            meta.insert(format!("{a}.attention.output_gate"), MetaValue::Bool(true));
        }
        if let Some(w) = spec.sliding_window {
            meta.insert(format!("{a}.attention.sliding_window"), i(w));
        }
        if let Some(types) = &spec.layer_types {
            meta.insert(
                format!("{a}.attention.layer_types"),
                MetaValue::Array(types.iter().map(|t| MetaValue::Str(t.clone())).collect()),
            );
            let (nk, nv, dk, dv, ks) = SYNTH_LINEAR;
            meta.insert(format!("{a}.ssm.conv_kernel"), i(ks));
            meta.insert(format!("{a}.ssm.state_size"), i(dk));
            meta.insert(format!("{a}.ssm.group_count"), i(nk));
            meta.insert(format!("{a}.ssm.time_step_rank"), i(nv));
            meta.insert(format!("{a}.ssm.inner_size"), i(nv * dv));
        }
        Self::from_raws(raws, spec.dtype, meta)
    }

    fn from_raws(raws: Vec<Raw>, dtype: DType, meta: HashMap<String, MetaValue>) -> Self {
        let mut infos = Vec::new();
        let mut data = Vec::new();
        for r in raws {
            let dt = if r.quant { dtype } else { DType::F32 };
            let offset = data.len() as u64;
            encode(dt, &r.vals, &mut data);
            infos.push(TensorInfo {
                name: r.name,
                dtype: dt,
                shape: r.shape,
                offset,
                len: data.len() as u64 - offset,
            });
        }
        Self {
            infos,
            data,
            meta,
            sha: "synthetic".to_string(),
        }
    }

    /// Same model with every tensor re-encoded as exact F32 (dequantised values).
    pub fn dequantized_f32(&self) -> Self {
        let raws = self
            .infos
            .iter()
            .map(|t| {
                let cols = *t.shape.last().unwrap();
                let rows: usize = t.shape.iter().product::<usize>() / cols;
                let bytes = self.tensor_bytes(t).unwrap();
                let rb = bytes.len() / rows;
                let mut vals = vec![0f32; rows * cols];
                for r in 0..rows {
                    dequant_row(
                        t.dtype,
                        &bytes[r * rb..(r + 1) * rb],
                        &mut vals[r * cols..(r + 1) * cols],
                    );
                }
                Raw {
                    name: t.name.clone(),
                    shape: t.shape.clone(),
                    vals,
                    quant: false,
                }
            })
            .collect();
        Self::from_raws(raws, DType::F32, self.meta.clone())
    }

    /// Same model as exact F32 with each tensor's values passed through `f(name, shape, vals)`.
    pub fn map_f32(&self, f: impl Fn(&str, &[usize], Vec<f32>) -> Vec<f32>) -> Self {
        let raws = self
            .infos
            .iter()
            .map(|t| Raw {
                name: t.name.clone(),
                shape: t.shape.clone(),
                vals: f(&t.name, &t.shape, self.tensor_f32(&t.name)),
                quant: false,
            })
            .collect();
        Self::from_raws(raws, DType::F32, self.meta.clone())
    }

    pub fn set_meta(&mut self, key: &str, v: MetaValue) {
        self.meta.insert(key.to_string(), v);
    }

    pub fn remove_meta(&mut self, key: &str) {
        self.meta.remove(key);
    }

    /// Reads a tensor back as f32 (for naive reference implementations in tests).
    pub fn tensor_f32(&self, name: &str) -> Vec<f32> {
        let t = self
            .infos
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("no tensor {name}"));
        let cols = *t.shape.last().unwrap();
        let rows: usize = t.shape.iter().product::<usize>() / cols;
        let bytes = self.tensor_bytes(t).unwrap();
        let rb = bytes.len() / rows;
        let mut vals = vec![0f32; rows * cols];
        for r in 0..rows {
            dequant_row(
                t.dtype,
                &bytes[r * rb..(r + 1) * rb],
                &mut vals[r * cols..(r + 1) * cols],
            );
        }
        vals
    }
}

impl ModelSource for SynthModel {
    fn tensors(&self) -> &[TensorInfo] {
        &self.infos
    }
    fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.meta.get(key)
    }
    fn tensor_bytes(&self, info: &TensorInfo) -> std::io::Result<&[u8]> {
        let (o, l) = (info.offset as usize, info.len as usize);
        self.data
            .get(o..o + l)
            .ok_or_else(|| std::io::Error::other("tensor out of range"))
    }
    fn weights_sha256(&self) -> &str {
        &self.sha
    }
}
