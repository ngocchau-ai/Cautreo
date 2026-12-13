//! Teacher traces: top-k logits from an 8/16-bit run, pinned to exact weights + tokenizer.
//! Owner: WS7. Format spec: docs/specs/TRACE_FORMAT.md (to write in D6).

#[derive(Clone, Debug, PartialEq)]
pub struct TraceHeader {
    pub format_version: u32,
    pub teacher_weights_sha256: String,
    pub tokenizer_sha256: String,
    pub teacher_dtype: String,
    pub top_k: u16,
    pub license: String,
}

/// One position: the token actually taken and the teacher's top-k (id, logprob).
#[derive(Clone, Debug, PartialEq)]
pub struct TraceStep {
    pub token: u32,
    pub topk: Vec<(u32, f32)>,
}

mod format;
mod record;
mod verify;

pub use format::{
    accept, crc32, read_trace, size_per_token, write_trace, TraceError, TraceReader, TraceWriter,
    ALLOWED_LICENSES, MAGIC,
};
pub use record::{
    doc_index_path, record_trace, record_trace_with, top_k_logprobs, DocEntry, DocIndex,
    RecordSummary,
};
pub use verify::{passes, verify_sample, VerifyReport};
