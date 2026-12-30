//! `cautreo-quant pack` engine (W4-4): quantise a model to mixed-bit QG with a true-bpw target.
//!
//! # Which tensors are quantised
//! * 2-D weights that are not embedding / lm head ("linear"): mixed QG, bits per row block
//!   chosen by `allocate_bits`. A linear tensor whose `cols` is not a multiple of `group`
//!   falls back to a fixed dtype (Q8_0, or F16 when `cols % 32 != 0`) and is counted as fixed.
//! * Embedding and lm head (`token_embd`, `embed_tokens`, `lm_head`, `output.weight`):
//!   Q8_0 by default (F16 when `cols % 32 != 0`). They are counted in the true bpw.
//! * Anything matching `--keep-f16` (glob with `*`, plain text = substring): F16.
//! * Everything that is not 2-D (norms, biases): F32.
//!
//! # True bpw accounting
//! `true_bpw = sum(tensor bytes) * 8 / sum(weights)` over ALL tensors of the model, scales and
//! zeros included. GGUF header, metadata and alignment padding are NOT counted (reported
//! separately as `file_bytes`). The fixed tensors are subtracted from the budget first, so
//! the linear layers get `(target * N_all - fixed_bits) / N_linear`, and the total stays <= target.
//!
//! # Split format (per-block dtype)
//! A GGUF tensor has one dtype, so each linear tensor `W` is written as row-block sub-tensors
//! `W.qg.0`, `W.qg.1`, ... (shape `[rows_k, cols]`, dtype `QG{bits_k, group}`) and the metadata key
//! `cautreo.split.W` holds `[[row_start, row_end, bits], ...]` (end exclusive). `load_mixed`
//! turns that back into `WeightView`s; the matvec concatenates their output rows.
//!
//! # Sensitivity
//! `weight` (default, no data needed): `(MSE at lo bits - MSE at hi bits) * mean_square(block)`
//! with the least-squares fit of `pack_row`. This is a weight-only proxy: [HYPOTHESIS] on
//! quality, to be judged by measured PPL. `act`: reads a calibration file and uses the
//! activation-weighted MSE difference `sum_c ms_c * err_c^2 / n`.
//!
//! # Calibration file (`--sensitivity act`)
//! Little endian: magic `CQCAL001`, `u32` entry count, then per entry `u32 name_len`, name
//! (UTF-8, the GGUF weight name), `u32 cols`, `cols` x `f32` mean square of the layer input
//! per column. Tensors without an entry fall back to `weight` mode (listed in the report).

use cautreo_formats::error::{FormatError, Result};
use cautreo_formats::gguf::{GgmlType, GgufFile, GgufWriter};
use cautreo_formats::hf::HfDir;
use cautreo_formats::{MetaValue, ModelSource};
use cautreo_kernels::dequant_row;
use cautreo_tensor::{f16_to_f32, f32_to_f16, DType, WeightView};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::{allocate_bits, pack_row};

fn bad(m: impl Into<String>) -> FormatError {
    FormatError::Invalid(m.into())
}

/// Name, shape (outermost first) of one source tensor.
#[derive(Clone, Debug)]
pub struct SrcTensor {
    pub name: String,
    pub shape: Vec<usize>,
}

/// What the packer needs from a model. `GgufFile` and `HfDir` implement it.
pub trait WeightSource {
    fn tensor_list(&self) -> Vec<SrcTensor>;
    /// Whole tensor as flat row-major f32 (dequantised when stored quantised).
    fn read_f32(&self, name: &str) -> Result<Vec<f32>>;
    /// Metadata copied into the output file.
    fn metadata(&self) -> Vec<(String, MetaValue)>;
}

impl WeightSource for GgufFile {
    fn tensor_list(&self) -> Vec<SrcTensor> {
        self.all_tensors()
            .iter()
            .map(|t| SrcTensor {
                name: t.name.clone(),
                shape: t.shape.clone(),
            })
            .collect()
    }
    fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.tensor_f32(name)
    }
    fn metadata(&self) -> Vec<(String, MetaValue)> {
        GgufFile::metadata(self).to_vec()
    }
}

/// Tensor list of any `ModelSource` (names as the source reports them).
fn source_list(src: &dyn ModelSource) -> Vec<SrcTensor> {
    src.tensors()
        .iter()
        .map(|t| SrcTensor {
            name: t.name.clone(),
            shape: t.shape.clone(),
        })
        .collect()
}

/// Whole tensor of any `ModelSource` as f32 (F32 / F16 / BF16 / Q8_0 / QG are decoded).
fn source_f32(src: &dyn ModelSource, name: &str) -> Result<Vec<f32>> {
    let t = src
        .tensors()
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| bad(format!("no tensor {name}")))?;
    let n: usize = t.shape.iter().product();
    let bytes = src
        .tensor_bytes(t)
        .map_err(|e| bad(format!("{name}: {e}")))?;
    if t.dtype.bytes_for(n) != Some(bytes.len()) {
        return Err(bad(format!("{name}: byte length mismatch")));
    }
    let mut out = vec![0f32; n];
    dequant_row(t.dtype, bytes, &mut out);
    Ok(out)
}

/// Adapter that lets any `ModelSource` (for example an in-memory fixture) be packed. Metadata
/// is not enumerable through `ModelSource`, so only the keys in `keys` are carried over.
pub struct SourceAdapter<'a, S: ModelSource> {
    pub src: &'a S,
    pub keys: Vec<String>,
}

impl<S: ModelSource> WeightSource for SourceAdapter<'_, S> {
    fn tensor_list(&self) -> Vec<SrcTensor> {
        source_list(self.src)
    }
    fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        source_f32(self.src, name)
    }
    fn metadata(&self) -> Vec<(String, MetaValue)> {
        self.keys
            .iter()
            .filter_map(|k| Some((k.clone(), self.src.meta(k)?.clone())))
            .collect()
    }
}

/// Metadata keys `HfDir` derives from `config.json` (see `cautreo_formats::hf`), per
/// architecture prefix. The packer must carry every one of them into the output GGUF, or the
/// decoder cannot rebuild the config. Keep in sync with `hf::config_meta`.
const HF_ARCH_KEYS: &[&str] = &[
    "block_count",
    "embedding_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "feed_forward_length",
    "context_length",
    "rope.freq_base",
    "attention.layer_norm_rms_epsilon",
    "vocab_size",
    "tie_embeddings",
    "attention.scale",
    "embedding_scale",
    "residual_scale",
    "logit_scale",
    "attention.sliding_window",
    "attention.layer_types",
];

/// A Hugging Face checkpoint packs like a GGUF: tensors are decoded to f32 under their GGUF
/// names. The tokenizer is NOT copied into the output; pass the HF directory to
/// `cautreo ppl --tokenizer <hf_dir>`.
impl WeightSource for HfDir {
    fn tensor_list(&self) -> Vec<SrcTensor> {
        source_list(self)
    }
    fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        source_f32(self, name)
    }
    fn metadata(&self) -> Vec<(String, MetaValue)> {
        let mut out = Vec::new();
        let mut push = |k: &str| {
            if let Some(v) = ModelSource::meta(self, k) {
                out.push((k.to_string(), v.clone()));
            }
        };
        push("general.architecture");
        push("cautreo.rope_layout");
        push("tokenizer.ggml.bos_token_id");
        push("tokenizer.ggml.eos_token_id");
        if let Some(MetaValue::Str(arch)) = ModelSource::meta(self, "general.architecture") {
            for k in HF_ARCH_KEYS {
                push(&format!("{arch}.{k}"));
            }
        }
        out
    }
}

/// Per-column mean squares of layer inputs, per weight name.
#[derive(Clone, Debug, Default)]
pub struct Calib(pub HashMap<String, Vec<f32>>);

const CALIB_MAGIC: &[u8; 8] = b"CQCAL001";

impl Calib {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut names: Vec<_> = self.0.keys().collect();
        names.sort();
        let mut o = CALIB_MAGIC.to_vec();
        o.extend((names.len() as u32).to_le_bytes());
        for n in names {
            let v = &self.0[n];
            o.extend((n.len() as u32).to_le_bytes());
            o.extend(n.as_bytes());
            o.extend((v.len() as u32).to_le_bytes());
            for x in v {
                o.extend(x.to_le_bytes());
            }
        }
        o
    }

    pub fn parse(b: &[u8]) -> Result<Self> {
        fn take<'a>(b: &'a [u8], p: &mut usize, n: usize) -> Result<&'a [u8]> {
            let s = b
                .get(*p..p.checked_add(n).ok_or(FormatError::Truncated("calib"))?)
                .ok_or(FormatError::Truncated("calib"))?;
            *p += n;
            Ok(s)
        }
        fn u32at(b: &[u8], p: &mut usize) -> Result<usize> {
            let s = take(b, p, 4)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
        }
        let mut p = 0;
        if take(b, &mut p, 8)? != CALIB_MAGIC {
            return Err(bad("calibration file: bad magic"));
        }
        let count = u32at(b, &mut p)?;
        let mut m = HashMap::new();
        for _ in 0..count {
            let nl = u32at(b, &mut p)?;
            let name = String::from_utf8(take(b, &mut p, nl)?.to_vec())
                .map_err(|_| bad("calibration file: name not UTF-8"))?;
            let cols = u32at(b, &mut p)?;
            let raw = take(b, &mut p, cols.checked_mul(4).ok_or(bad("calib size"))?)?;
            let v = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            m.insert(name, v);
        }
        Ok(Calib(m))
    }
}

#[derive(Clone, Debug, Default)]
pub enum Sensitivity {
    #[default]
    Weight,
    Act(Calib),
}

#[derive(Clone, Debug)]
pub struct PackOptions {
    pub target_bpw: f64,
    pub lo: u8,
    pub hi: u8,
    pub group: usize,
    /// Rows per allocation block (the last block of a tensor may be shorter).
    pub block_rows: usize,
    pub keep_f16: Vec<String>,
    pub sensitivity: Sensitivity,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            target_bpw: 3.5,
            lo: 2,
            hi: 4,
            group: 64,
            block_rows: 32,
            keep_f16: Vec::new(),
            sensitivity: Sensitivity::Weight,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Linear,
    Embedding,
    Other,
}

impl Role {
    fn as_str(self) -> &'static str {
        match self {
            Role::Linear => "linear",
            Role::Embedding => "embedding",
            Role::Other => "other",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorReport {
    pub name: String,
    pub shape: Vec<usize>,
    pub role: Role,
    /// "QG-mixed" or the fixed dtype name.
    pub dtype: String,
    pub weights: usize,
    pub bytes: usize,
    /// `(row_start, row_end, bits)` for mixed tensors.
    pub blocks: Vec<(usize, usize, u8)>,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub tensors: Vec<TensorReport>,
    /// Linear tensors that had no calibration entry in `act` mode.
    pub act_fallback: Vec<String>,
    pub file_bytes: usize,
}

impl Report {
    pub fn total_weights(&self) -> usize {
        self.tensors.iter().map(|t| t.weights).sum()
    }
    pub fn total_bytes(&self) -> usize {
        self.tensors.iter().map(|t| t.bytes).sum()
    }
    pub fn true_bpw(&self) -> f64 {
        self.total_bytes() as f64 * 8.0 / self.total_weights().max(1) as f64
    }
    fn role_bpw(&self, role: Role) -> f64 {
        let (b, w) = self
            .tensors
            .iter()
            .filter(|t| t.role == role)
            .fold((0, 0), |(b, w), t| (b + t.bytes, w + t.weights));
        b as f64 * 8.0 / w.max(1) as f64
    }
    /// bpw over linear layers only (scales included).
    pub fn linear_bpw(&self) -> f64 {
        self.role_bpw(Role::Linear)
    }

    /// Bench-style JSON, evidence label MEASURED (sizes), quality [HYPOTHESIS] until PPL is run.
    pub fn to_json(&self, input: &str, output: &str, o: &PackOptions) -> serde_json::Value {
        use serde_json::json;
        let mut hist: std::collections::BTreeMap<u8, (usize, usize)> = Default::default();
        let mut fixed_bytes = 0;
        let mut qg_bytes = 0;
        for t in &self.tensors {
            if t.dtype == "QG-mixed" {
                qg_bytes += t.bytes;
            } else {
                fixed_bytes += t.bytes;
            }
            for &(s, e, b) in &t.blocks {
                let h = hist.entry(b).or_default();
                h.0 += 1;
                h.1 += (e - s) * t.shape[1];
            }
        }
        let histogram: serde_json::Map<_, _> = hist
            .iter()
            .map(|(b, (blocks, weights))| {
                (b.to_string(), json!({"blocks": blocks, "weights": weights}))
            })
            .collect();
        let tensors: Vec<_> = self
            .tensors
            .iter()
            .map(|t| {
                json!({
                    "name": t.name, "shape": t.shape, "role": t.role.as_str(),
                    "dtype": t.dtype, "weights": t.weights, "bytes": t.bytes,
                    "bpw": t.bytes as f64 * 8.0 / t.weights.max(1) as f64,
                    "blocks": t.blocks.iter().map(|(s, e, b)| json!([s, e, b])).collect::<Vec<_>>(),
                })
            })
            .collect();
        json!({
            "schema": "cautreo.quant.pack.v1",
            "label": "MEASURED",
            "quality_label": "[HYPOTHESIS] until PPL is measured at this bpw",
            "input": input, "output": output,
            "target_bpw": o.target_bpw, "lo": o.lo, "hi": o.hi,
            "group": o.group, "block_rows": o.block_rows,
            "sensitivity": match o.sensitivity { Sensitivity::Weight => "weight", Sensitivity::Act(_) => "act" },
            "act_fallback_tensors": self.act_fallback,
            "total_weights": self.total_weights(),
            "total_bytes": self.total_bytes(),
            "bytes_quantised_qg": qg_bytes,
            "bytes_kept_fixed": fixed_bytes,
            "true_bpw": self.true_bpw(),
            "linear_bpw": self.linear_bpw(),
            "embedding_bpw": self.role_bpw(Role::Embedding),
            "file_bytes": self.file_bytes,
            "bits_histogram": histogram,
            "tensors": tensors,
        })
    }
}

fn glob(pat: &str, s: &str) -> bool {
    if !pat.contains('*') {
        return s.contains(pat);
    }
    fn rec(p: &[u8], s: &[u8]) -> bool {
        match p.split_first() {
            None => s.is_empty(),
            Some((b'*', rest)) => (0..=s.len()).any(|i| rec(rest, &s[i..])),
            Some((c, rest)) => s.first() == Some(c) && rec(rest, &s[1..]),
        }
    }
    rec(pat.as_bytes(), s.as_bytes())
}

fn role_of(name: &str, shape: &[usize]) -> Role {
    if shape.len() != 2 {
        Role::Other
    } else if name == "output.weight"
        || ["token_embd", "embed_tokens", "lm_head"]
            .iter()
            .any(|p| name.contains(p))
    {
        Role::Embedding
    } else {
        Role::Linear
    }
}

fn dtype_name(d: DType) -> String {
    match d {
        DType::F32 => "F32".into(),
        DType::F16 => "F16".into(),
        DType::BF16 => "BF16".into(),
        DType::Q8_0 => "Q8_0".into(),
        DType::QG { bits, group } => format!("QG{{{bits},{group}}}"),
        DType::Q4K => "Q4_K".into(),
        DType::Q5K => "Q5_K".into(),
        DType::Q6K => "Q6_K".into(),
        DType::Q4_0 => "Q4_0".into(),
        DType::Q5_0 => "Q5_0".into(),
        DType::Q2K => "Q2_K".into(),
        DType::IQ1S => "IQ1_S".into(),
        DType::IQ2XXS => "IQ2_XXS".into(),
        DType::IQ1M => "IQ1_M".into(),
        DType::IQ2XS => "IQ2_XS".into(),
        DType::IQ3S => "IQ3_S".into(),
        DType::IQ4NL => "IQ4_NL".into(),
        DType::IQ4XS => "IQ4_XS".into(),
        DType::Q1_0 => "Q1_0".into(),
        // in-memory layouts, never read from or written to a file
        DType::EX2 | DType::EX3A | DType::EX3B | DType::EX3C | DType::ET3 | DType::EG8 | DType::EG9 | DType::ED4 | DType::ED5 => format!("{d:?}"),
        DType::I8 => "I8".into(),
        DType::Ben(s) => format!("BEN{s}"),
    }
}

fn encode_f16(x: &[f32]) -> Vec<u8> {
    x.iter()
        .flat_map(|v| f32_to_f16(*v).to_le_bytes())
        .collect()
}

fn encode_q8_0(x: &[f32]) -> Vec<u8> {
    let mut o = Vec::with_capacity(x.len() / 32 * 34);
    for blk in x.as_chunks::<32>().0 {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let h = f32_to_f16(amax / 127.0);
        let d = f16_to_f32(h);
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        o.extend(h.to_le_bytes());
        o.extend(
            blk.iter()
                .map(|v| (v * id).round().clamp(-127.0, 127.0) as i8 as u8),
        );
    }
    o
}

fn encode_fixed(x: &[f32], d: DType) -> Vec<u8> {
    match d {
        DType::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::Q8_0 => encode_q8_0(x),
        _ => encode_f16(x),
    }
}

/// Run `f(0..n)` on all cores; results come back in index order (deterministic).
fn par_map<T: Send>(n: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Option<T>>> = Mutex::new((0..n).map(|_| None).collect());
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(n.max(1));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let v = f(i);
                out.lock().unwrap()[i] = Some(v);
            });
        }
    });
    out.into_inner()
        .unwrap()
        .into_iter()
        .map(|v| v.unwrap())
        .collect()
}

/// Sum of (column-weighted) squared reconstruction error of `rows` packed at `bits`.
fn block_sse(data: &[f32], cols: usize, group: usize, bits: u8, w: Option<&[f32]>) -> f64 {
    let dt = DType::QG {
        bits,
        group: group as u8,
    };
    let mut out = vec![0f32; cols];
    let mut sse = 0.0;
    for row in data.chunks_exact(cols) {
        dequant_row(dt, &pack_row(row, bits, group), &mut out);
        for (c, (a, b)) in out.iter().zip(row).enumerate() {
            let e = (*a as f64 - *b as f64).powi(2);
            sse += e * w.map_or(1.0, |w| w[c] as f64);
        }
    }
    sse
}

enum Plan {
    Fixed(DType),
    Mixed,
}

fn validate(o: &PackOptions) -> Result<()> {
    if !matches!(o.group, 32 | 64 | 128) {
        return Err(bad("--group must be 32, 64 or 128"));
    }
    if o.lo < 1 || o.hi > 8 || o.lo > o.hi {
        return Err(bad("need 1 <= lo <= hi <= 8"));
    }
    if o.block_rows == 0 || !o.target_bpw.is_finite() {
        return Err(bad("bad block_rows or target_bpw"));
    }
    Ok(())
}

/// Quantise `src` and return the GGUF bytes plus the report.
pub fn pack_model(src: &dyn WeightSource, o: &PackOptions) -> Result<(Vec<u8>, Report)> {
    validate(o)?;
    let list = src.tensor_list();
    let plans: Vec<(Role, Plan)> = list
        .iter()
        .map(|t| {
            let role = role_of(&t.name, &t.shape);
            let cols = t.shape.last().copied().unwrap_or(0);
            let small = |d: DType| if cols % 32 == 0 { d } else { DType::F16 };
            let plan = if role == Role::Other {
                Plan::Fixed(DType::F32)
            } else if o.keep_f16.iter().any(|p| glob(p, &t.name)) {
                Plan::Fixed(DType::F16)
            } else if role == Role::Embedding || cols % o.group != 0 {
                Plan::Fixed(small(DType::Q8_0))
            } else {
                Plan::Mixed
            };
            (role, plan)
        })
        .collect();

    let n_all: usize = list.iter().map(|t| t.shape.iter().product::<usize>()).sum();
    let mut fixed_bits = 0.0;
    let mut n_mixed = 0usize;
    for (t, (_, p)) in list.iter().zip(&plans) {
        let n: usize = t.shape.iter().product();
        match p {
            Plan::Fixed(d) => {
                fixed_bits += d.bytes_for(n).ok_or_else(|| bad("fixed size"))? as f64 * 8.0
            }
            Plan::Mixed => n_mixed += n,
        }
    }

    // Pass 1: sensitivity per row block, for every mixed tensor, one tensor in memory at a time.
    let mut sens = Vec::new();
    let mut sizes = Vec::new();
    let mut report = Report::default();
    for (t, (_, p)) in list.iter().zip(&plans) {
        if !matches!(p, Plan::Mixed) {
            continue;
        }
        let (rows, cols) = (t.shape[0], t.shape[1]);
        let data = src.read_f32(&t.name)?;
        if data.len() != rows * cols {
            return Err(bad(format!("{}: read {} values", t.name, data.len())));
        }
        let calib = match &o.sensitivity {
            Sensitivity::Act(c) => match c.0.get(&t.name) {
                Some(v) if v.len() == cols => Some(v.as_slice()),
                Some(_) => return Err(bad(format!("{}: calibration cols mismatch", t.name))),
                None => {
                    report.act_fallback.push(t.name.clone());
                    None
                }
            },
            Sensitivity::Weight => None,
        };
        let nblocks = rows.div_ceil(o.block_rows);
        let s = par_map(nblocks, &|b| {
            let r0 = b * o.block_rows;
            let r1 = (r0 + o.block_rows).min(rows);
            let blk = &data[r0 * cols..r1 * cols];
            let n = blk.len() as f64;
            let d = block_sse(blk, cols, o.group, o.lo, calib)
                - block_sse(blk, cols, o.group, o.hi, calib);
            let scale = if calib.is_some() {
                1.0
            } else {
                blk.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / n
            };
            d / n * scale
        });
        for (b, v) in s.into_iter().enumerate() {
            sens.push(v);
            sizes.push(o.block_rows.min(rows - b * o.block_rows) * cols);
        }
    }

    // Budget: fixed tensors first, the rest goes to the linear layers.
    let bits = if n_mixed == 0 {
        Vec::new()
    } else {
        let overhead = 32.0 / o.group as f64;
        let lin_target = (o.target_bpw * n_all as f64 - fixed_bits) / n_mixed as f64 - overhead;
        if lin_target < o.lo as f64 {
            return Err(bad(format!(
                "target {} bpw unreachable: fixed tensors take {:.3} bpw of the budget, linear layers \
                 would need {:.3} payload bits < lo {} (scale overhead {overhead})",
                o.target_bpw,
                fixed_bits / n_all as f64,
                lin_target,
                o.lo
            )));
        }
        allocate_bits(&sens, &sizes, o.lo, o.hi, lin_target - 1e-9)
    };

    // Pass 2: pack and write.
    let mut w = GgufWriter::new();
    for (k, v) in src.metadata() {
        if !k.starts_with("cautreo.split.") {
            w.meta(&k, v);
        }
    }
    let mut unit = 0;
    let mut splits = Vec::new();
    for (t, (role, p)) in list.iter().zip(&plans) {
        let n: usize = t.shape.iter().product();
        let data = src.read_f32(&t.name)?;
        if data.len() != n {
            return Err(bad(format!("{}: read {} values", t.name, data.len())));
        }
        match p {
            Plan::Fixed(d) => {
                let bytes = encode_fixed(&data, *d);
                report.tensors.push(TensorReport {
                    name: t.name.clone(),
                    shape: t.shape.clone(),
                    role: *role,
                    dtype: dtype_name(*d),
                    weights: n,
                    bytes: bytes.len(),
                    blocks: Vec::new(),
                });
                w.tensor(&t.name, *d, &t.shape, bytes)?;
            }
            Plan::Mixed => {
                let (rows, cols) = (t.shape[0], t.shape[1]);
                let nblocks = rows.div_ceil(o.block_rows);
                let tb = &bits[unit..unit + nblocks];
                let packed = par_map(nblocks, &|b| {
                    let r0 = b * o.block_rows;
                    let r1 = (r0 + o.block_rows).min(rows);
                    let mut v = Vec::new();
                    for r in r0..r1 {
                        v.extend(pack_row(&data[r * cols..(r + 1) * cols], tb[b], o.group));
                    }
                    v
                });
                unit += nblocks;
                let mut blocks = Vec::new();
                let mut total = 0;
                let mut ranges = Vec::new();
                for (b, bytes) in packed.into_iter().enumerate() {
                    let r0 = b * o.block_rows;
                    let r1 = (r0 + o.block_rows).min(rows);
                    let dt = DType::QG {
                        bits: tb[b],
                        group: o.group as u8,
                    };
                    total += bytes.len();
                    w.tensor(&format!("{}.qg.{b}", t.name), dt, &[r1 - r0, cols], bytes)?;
                    blocks.push((r0, r1, tb[b]));
                    ranges.push(MetaValue::Array(vec![
                        MetaValue::Int(r0 as i64),
                        MetaValue::Int(r1 as i64),
                        MetaValue::Int(tb[b] as i64),
                    ]));
                }
                splits.push((
                    format!("cautreo.split.{}", t.name),
                    MetaValue::Array(ranges),
                ));
                report.tensors.push(TensorReport {
                    name: t.name.clone(),
                    shape: t.shape.clone(),
                    role: *role,
                    dtype: "QG-mixed".into(),
                    weights: n,
                    bytes: total,
                    blocks,
                });
            }
        }
    }
    for (k, v) in splits {
        w.meta(&k, v);
    }
    w.meta("cautreo.quant.target_bpw", MetaValue::Float(o.target_bpw));
    w.meta("cautreo.quant.group", MetaValue::Int(o.group as i64));
    let out = w.to_bytes()?;
    report.file_bytes = out.len();
    Ok((out, report))
}

/// Reads the row-block split of `name` written by `pack_model`: `(row range, view)` in row
/// order, ranges contiguous from row 0.
pub fn load_mixed<'a>(f: &'a GgufFile, name: &str) -> Result<Vec<(Range<usize>, WeightView<'a>)>> {
    let key = format!("cautreo.split.{name}");
    let Some(MetaValue::Array(items)) = cautreo_formats::ModelSource::meta(f, &key) else {
        return Err(bad(format!("no split metadata {key}")));
    };
    let mut out = Vec::with_capacity(items.len());
    let mut expect = 0usize;
    for (k, it) in items.iter().enumerate() {
        let (s, e, b) = match it {
            MetaValue::Array(a) => match a.as_slice() {
                [MetaValue::Int(s), MetaValue::Int(e), MetaValue::Int(b)]
                    if *s >= 0 && e > s && (1..=8).contains(b) =>
                {
                    (*s as usize, *e as usize, *b as u8)
                }
                _ => return Err(bad(format!("{key}[{k}]: want [start, end, bits]"))),
            },
            _ => return Err(bad(format!("{key}[{k}]: not an array"))),
        };
        if s != expect {
            return Err(bad(format!("{key}[{k}]: gap or overlap at row {s}")));
        }
        expect = e;
        let sub = format!("{name}.qg.{k}");
        let t = f
            .find(&sub)
            .ok_or_else(|| bad(format!("missing tensor {sub}")))?;
        let GgmlType::Qg { bits, group } = t.ggml_type else {
            return Err(bad(format!("{sub}: not a QG tensor")));
        };
        if bits != b || t.shape.len() != 2 || t.shape[0] != e - s {
            return Err(bad(format!("{sub}: disagrees with {key}")));
        }
        let view = WeightView::new(
            DType::QG { bits, group },
            t.shape[0],
            t.shape[1],
            f.tensor_raw(&sub)?,
        )
        .map_err(|e| bad(format!("{sub}: {e:?}")))?;
        out.push((s..e, view));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mem {
        t: Vec<(String, Vec<usize>, Vec<f32>)>,
    }
    impl WeightSource for Mem {
        fn tensor_list(&self) -> Vec<SrcTensor> {
            self.t
                .iter()
                .map(|(n, s, _)| SrcTensor {
                    name: n.clone(),
                    shape: s.clone(),
                })
                .collect()
        }
        fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
            Ok(self.t.iter().find(|t| t.0 == name).unwrap().2.clone())
        }
        fn metadata(&self) -> Vec<(String, MetaValue)> {
            vec![(
                "general.architecture".into(),
                MetaValue::Str("llama".into()),
            )]
        }
    }

    fn rnd(n: usize, seed: u64, amp: f32) -> Vec<f32> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * amp
            })
            .collect()
    }

    fn model() -> Mem {
        let mut hot = rnd(64 * 128, 7, 1.0);
        // rows 0..32 get 10x larger and spikier values: clearly the most sensitive block
        for v in hot[..32 * 128].iter_mut() {
            *v *= 10.0;
        }
        Mem {
            t: vec![
                (
                    "token_embd.weight".into(),
                    vec![40, 128],
                    rnd(40 * 128, 1, 1.0),
                ),
                ("blk.0.attn_norm.weight".into(), vec![128], vec![1.0; 128]),
                ("blk.0.ffn_up.weight".into(), vec![64, 128], hot),
                (
                    "blk.0.ffn_down.weight".into(),
                    vec![50, 128],
                    rnd(50 * 128, 3, 1.0),
                ),
                ("blk.0.odd.weight".into(), vec![4, 96], rnd(4 * 96, 4, 1.0)),
                ("output.weight".into(), vec![8, 128], rnd(8 * 128, 5, 1.0)),
            ],
        }
    }

    fn opts() -> PackOptions {
        PackOptions {
            target_bpw: 5.5,
            group: 64,
            hi: 5,
            block_rows: 16,
            ..Default::default()
        }
    }

    #[test]
    fn pack_reads_back_and_report_matches_file() {
        let m = model();
        let o = opts();
        let (bytes, rep) = pack_model(&m, &o).unwrap();
        let f = GgufFile::parse(bytes).unwrap();

        // recompute numbers from the written file
        let (mut fb, mut fw) = (0usize, 0usize);
        for t in f.all_tensors() {
            fb += t.len as usize;
            fw += t.n_elems();
        }
        // sub-tensors are the same weights as the report's mixed tensors
        assert_eq!(fw, rep.total_weights());
        assert_eq!(fb, rep.total_bytes());
        assert_eq!(rep.true_bpw(), fb as f64 * 8.0 / fw as f64);
        assert!(rep.true_bpw() <= o.target_bpw, "{}", rep.true_bpw());
        assert!(rep.file_bytes >= fb);

        // roles and dtypes
        let by = |n: &str| rep.tensors.iter().find(|t| t.name == n).unwrap();
        assert_eq!(by("token_embd.weight").dtype, "Q8_0");
        assert_eq!(by("output.weight").dtype, "Q8_0");
        assert_eq!(by("blk.0.attn_norm.weight").dtype, "F32");
        assert_eq!(by("blk.0.odd.weight").dtype, "Q8_0"); // cols 96 % 64 != 0
        assert_eq!(by("blk.0.ffn_up.weight").dtype, "QG-mixed");
        // more bits go to the hot block
        let up = &by("blk.0.ffn_up.weight").blocks;
        assert!(up[0].2 >= up[3].2, "{up:?}");
        assert!(up.iter().any(|b| b.2 > o.lo));

        // every mixed block dequantises within the error expected from its bit width
        for tname in ["blk.0.ffn_up.weight", "blk.0.ffn_down.weight"] {
            let src = &m.t.iter().find(|t| t.0 == tname).unwrap().2;
            let parts = load_mixed(&f, tname).unwrap();
            let mut next = 0;
            for (range, v) in &parts {
                assert_eq!(range.start, next);
                next = range.end;
                let DType::QG { bits, .. } = v.dtype else {
                    panic!()
                };
                let mut out = vec![0f32; v.cols];
                let rb = v.dtype.bytes_for(v.cols).unwrap();
                for r in 0..v.rows {
                    dequant_row(v.dtype, &v.bytes[r * rb..(r + 1) * rb], &mut out);
                    let orig = &src[(range.start + r) * v.cols..(range.start + r + 1) * v.cols];
                    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                    for x in orig {
                        lo = lo.min(*x);
                        hi = hi.max(*x);
                    }
                    // LS fit minimises MSE, not max error: allow 0.8 step of the row range (+ f16 slack)
                    let tol = (hi - lo) / ((1u32 << bits) - 1) as f32 * 0.8
                        + 2e-3 * hi.abs().max(lo.abs());
                    let err = out
                        .iter()
                        .zip(orig)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    assert!(err <= tol, "{tname} row {r}: {err} > {tol} at {bits} bits");
                }
            }
            assert_eq!(next, src.len() / 128);
        }
    }

    #[test]
    fn linear_bpw_and_histogram_in_report() {
        let (_, rep) = pack_model(&model(), &opts()).unwrap();
        let j = rep.to_json("in", "out", &opts());
        assert_eq!(j["label"], "MEASURED");
        assert_eq!(
            j["total_bytes"].as_u64().unwrap() as usize,
            rep.total_bytes()
        );
        let hist = j["bits_histogram"].as_object().unwrap();
        let hw: u64 = hist.values().map(|v| v["weights"].as_u64().unwrap()).sum();
        assert_eq!(hw, (64 + 50) * 128);
        assert!(rep.linear_bpw() > 0.0 && rep.linear_bpw() < 8.5);
    }

    #[test]
    fn keep_f16_pattern_and_unreachable_target() {
        let mut o = opts();
        o.target_bpw = 7.0;
        o.keep_f16 = vec!["odd".into(), "token_*".into()];
        let (_, rep) = pack_model(&model(), &o).unwrap();
        let by = |n: &str| rep.tensors.iter().find(|t| t.name == n).unwrap();
        assert_eq!(by("blk.0.odd.weight").dtype, "F16");
        assert_eq!(by("token_embd.weight").dtype, "F16");
        assert!(rep.true_bpw() <= o.target_bpw);
        let mut tight = opts();
        tight.target_bpw = 2.5; // fixed Q8_0 + overhead make this impossible
        assert!(pack_model(&model(), &tight).is_err());
    }

    #[test]
    fn act_sensitivity_changes_allocation_and_calib_roundtrips() {
        let m = model();
        let mut c = Calib::default();
        // only the last column block of ffn_down matters
        let mut ms = vec![0.0f32; 128];
        ms[100] = 1000.0;
        c.0.insert("blk.0.ffn_down.weight".into(), ms);
        let parsed = Calib::parse(&c.to_bytes()).unwrap();
        assert_eq!(parsed.0, c.0);
        assert!(Calib::parse(b"nope").is_err());
        let mut o = opts();
        o.sensitivity = Sensitivity::Act(parsed);
        let (_, rep) = pack_model(&m, &o).unwrap();
        assert!(rep.true_bpw() <= o.target_bpw);
        assert_eq!(rep.act_fallback, vec!["blk.0.ffn_up.weight".to_string()]);
    }

    #[test]
    fn deterministic_output() {
        let a = pack_model(&model(), &opts()).unwrap().0;
        let b = pack_model(&model(), &opts()).unwrap().0;
        assert_eq!(a, b);
    }

    #[test]
    fn gguf_source_matches_memory_source() {
        let m = model();
        let mut w = GgufWriter::new();
        w.meta("general.architecture", MetaValue::Str("llama".into()));
        for (n, s, d) in &m.t {
            let b: Vec<u8> = d.iter().flat_map(|v| v.to_le_bytes()).collect();
            w.tensor(n, DType::F32, s, b).unwrap();
        }
        let dir = std::env::temp_dir().join(format!("cqpack-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = dir.join("in.gguf");
        w.write_to(&p1).unwrap();
        let src = GgufFile::open(&p1).unwrap();
        let (from_file, _) = pack_model(&src, &opts()).unwrap();
        let (from_mem, _) = pack_model(&m, &opts()).unwrap();
        assert_eq!(from_file, from_mem);
        let out = dir.join("out.gguf");
        std::fs::write(&out, &from_file).unwrap();
        let f = GgufFile::open(&out).unwrap();
        assert!(load_mixed(&f, "no.such").is_err());
        assert_eq!(load_mixed(&f, "blk.0.ffn_up.weight").unwrap().len(), 4);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn glob_matching() {
        assert!(glob("ffn", "blk.0.ffn_up.weight"));
        assert!(glob("blk.*.ffn_up*", "blk.12.ffn_up.weight"));
        assert!(!glob("blk.*.ffn_up", "blk.12.ffn_up.weight"));
    }
}
