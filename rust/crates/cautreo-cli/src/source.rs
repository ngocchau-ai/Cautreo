//! Model source opening: a GGUF file or a Hugging Face directory.
use cautreo_formats::gguf::GgufFile;
use cautreo_formats::hf::HfDir;
use cautreo_formats::tokenizer::BpeTokenizer;
use cautreo_formats::{MetaValue, ModelSource, TensorInfo};
use std::path::Path;

pub enum AnySource {
    Gguf(GgufFile),
    Hf(Box<HfDir>),
}

impl AnySource {
    fn inner(&self) -> &dyn ModelSource {
        match self {
            AnySource::Gguf(g) => g,
            AnySource::Hf(h) => h.as_ref(),
        }
    }

    /// Tokenizer of the model when it carries one.
    pub fn tokenizer(&self) -> Result<Option<BpeTokenizer>, String> {
        match self {
            AnySource::Gguf(g) => BpeTokenizer::from_source(g)
                .map(Some)
                .map_err(|e| e.to_string()),
            AnySource::Hf(h) => h.tokenizer().map_err(|e| e.to_string()),
        }
    }
}

impl ModelSource for AnySource {
    fn tensors(&self) -> &[TensorInfo] {
        self.inner().tensors()
    }
    fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.inner().meta(key)
    }
    fn tensor_bytes(&self, info: &TensorInfo) -> std::io::Result<&[u8]> {
        self.inner().tensor_bytes(info)
    }
    fn weights_sha256(&self) -> &str {
        self.inner().weights_sha256()
    }
}

/// Opens `path`: a directory is a Hugging Face checkpoint (`HfDir`), a file is GGUF.
pub fn open_source(path: &Path) -> Result<AnySource, String> {
    if path.is_dir() {
        return HfDir::open(path)
            .map(|h| AnySource::Hf(Box::new(h)))
            .map_err(|e| format!("{}: {e}", path.display()));
    }
    let g = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    register_packed(&g).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(AnySource::Gguf(g))
}

/// Metadata key listing the tensors stored in the p4u8 layout (`cautreo_kernels::packed`).
pub const PACKED_KEY: &str = "cautreo.packed_tensors";

/// Registers every packed tensor of `g` with the kernels. A packed file needs the int8 path
/// (`CAUTREO_Q8_INT8` not 0) and AVX-512 VNNI; otherwise it is refused with a clear error.
fn register_packed(g: &GgufFile) -> Result<(), String> {
    let Some((_, MetaValue::Array(names))) = g.metadata().iter().find(|(k, _)| k == PACKED_KEY)
    else {
        return Ok(());
    };
    if !cautreo_kernels::packed::packed_supported() {
        return Err("packed model needs AVX-512 VNNI; repack it with an unpacked GGUF".into());
    }
    if !cautreo_kernels::q8_int8() {
        return Err("packed model needs CAUTREO_Q8_INT8 on (int8 activations)".into());
    }
    for n in names {
        let MetaValue::Str(n) = n else {
            return Err(format!("{PACKED_KEY}: not a string"));
        };
        let t = g.find(n).ok_or_else(|| format!("{PACKED_KEY}: no tensor {n}"))?;
        if t.ggml_type.dtype() != Some(cautreo_tensor::DType::Q8_0) || t.shape.len() != 2 {
            return Err(format!("{PACKED_KEY}: {n} is not a 2-D Q8_0 tensor"));
        }
        let bytes = g.tensor_raw(n).map_err(|e| e.to_string())?;
        cautreo_kernels::packed::register_packed(bytes, t.shape[0], t.shape[1])
            .map_err(|e| format!("{n}: {e}"))?;
    }
    Ok(())
}

/// `cautreo pack IN OUT`: rewrites every 2-D Q8_0 tensor with rows % 4 == 0 in the p4u8
/// layout (same byte count) and lists them under [`PACKED_KEY`]. Returns how many it packed.
pub fn pack_gguf(input: &Path, output: &Path) -> Result<usize, String> {
    let g = GgufFile::open(input).map_err(|e| format!("{}: {e}", input.display()))?;
    if g.metadata().iter().any(|(k, _)| k == PACKED_KEY) {
        return Err("input is already packed".into());
    }
    let mut w = cautreo_formats::gguf::GgufWriter::new();
    for (k, v) in g.metadata() {
        w.meta(k, v.clone());
    }
    let mut packed = Vec::new();
    for t in g.all_tensors() {
        let dt = t
            .ggml_type
            .dtype()
            .ok_or_else(|| format!("tensor {}: unsupported type", t.name))?;
        let raw = g.tensor_raw(&t.name).map_err(|e| e.to_string())?;
        let pack = dt == cautreo_tensor::DType::Q8_0
            && t.shape.len() == 2
            && t.shape[0].is_multiple_of(4)
            && t.shape[1].is_multiple_of(32);
        let bytes = if pack {
            packed.push(MetaValue::Str(t.name.clone()));
            cautreo_kernels::packed::pack_q8_0(raw, t.shape[0], t.shape[1])
        } else {
            raw.to_vec()
        };
        w.tensor(&t.name, dt, &t.shape, bytes).map_err(|e| e.to_string())?;
    }
    let n = packed.len();
    w.meta(PACKED_KEY, MetaValue::Array(packed));
    w.write_to(output).map_err(|e| e.to_string())?;
    Ok(n)
}
