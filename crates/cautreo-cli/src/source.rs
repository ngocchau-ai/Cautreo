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
    GgufFile::open(path)
        .map(AnySource::Gguf)
        .map_err(|e| format!("{}: {e}", path.display()))
}
