//! W7-3: trace recorder and the document index sidecar. Spec: docs/specs/TRACE_FORMAT.md.
//!
//! Step semantics (same as `verify_sample`): step `p` of a document holds `token = tokens[p]` and the
//! teacher's top-k over the distribution that produced it, i.e. the logits after `tokens[..p]`.
//! A document of `n` tokens therefore yields `n - 1` steps; `tokens[0]` is stored as `first_token`
//! in the sidecar so the document stays recoverable.
use crate::format::{crc32, TraceWriter};
use crate::{TraceError, TraceHeader, TraceStep};
use cautreo_formats::ModelSource;
use cautreo_models::{DecoderModel, Model};
use std::collections::BTreeSet;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const DOCS_MAGIC: [u8; 4] = *b"CTRD";
/// Cap on the doc-id length and on the entry count read from a sidecar (allocation guard).
const MAX_ID: usize = 1024;
const MAX_ENTRIES: u64 = 1 << 32;

/// One document: `len` consecutive steps starting at `start_step`; `first_token` is `tokens[0]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocEntry {
    pub doc_id: String,
    pub start_step: u64,
    pub len: u64,
    pub first_token: u32,
}

/// Sidecar `<trace>.docs`, bound to the trace by its CRC.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocIndex {
    pub trace_crc: u32,
    pub entries: Vec<DocEntry>,
}

fn bad(s: impl Into<String>) -> TraceError {
    TraceError::BadStep(s.into())
}

impl DocIndex {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&DOCS_MAGIC);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&self.trace_crc.to_le_bytes());
        b.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());
        for e in &self.entries {
            b.extend_from_slice(&(e.doc_id.len() as u16).to_le_bytes());
            b.extend_from_slice(e.doc_id.as_bytes());
            b.extend_from_slice(&e.start_step.to_le_bytes());
            b.extend_from_slice(&e.len.to_le_bytes());
            b.extend_from_slice(&e.first_token.to_le_bytes());
        }
        let crc = crc32(&b);
        b.extend_from_slice(&crc.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, TraceError> {
        if b.len() < 4 + 4 + 4 + 8 + 4 {
            return Err(TraceError::Truncated);
        }
        let (body, tail) = b.split_at(b.len() - 4);
        if crc32(body) != u32::from_le_bytes(tail.try_into().unwrap()) {
            return Err(TraceError::BadChecksum);
        }
        if body[..4] != DOCS_MAGIC {
            return Err(TraceError::BadMagic);
        }
        let ver = u32::from_le_bytes(body[4..8].try_into().unwrap());
        if ver != 1 {
            return Err(TraceError::UnsupportedVersion(ver));
        }
        let trace_crc = u32::from_le_bytes(body[8..12].try_into().unwrap());
        let n = u64::from_le_bytes(body[12..20].try_into().unwrap());
        if n > MAX_ENTRIES {
            return Err(bad("too many entries"));
        }
        let mut p = 20usize;
        let mut take = |len: usize| -> Result<&[u8], TraceError> {
            let s = body.get(p..p + len).ok_or(TraceError::Truncated)?;
            p += len;
            Ok(s)
        };
        let mut entries = Vec::new();
        for _ in 0..n {
            let l = u16::from_le_bytes(take(2)?.try_into().unwrap()) as usize;
            if l > MAX_ID {
                return Err(bad("doc id too long"));
            }
            let doc_id =
                String::from_utf8(take(l)?.to_vec()).map_err(|_| bad("doc id not utf-8"))?;
            let start_step = u64::from_le_bytes(take(8)?.try_into().unwrap());
            let len = u64::from_le_bytes(take(8)?.try_into().unwrap());
            let first_token = u32::from_le_bytes(take(4)?.try_into().unwrap());
            entries.push(DocEntry {
                doc_id,
                start_step,
                len,
                first_token,
            });
        }
        if p != body.len() {
            return Err(TraceError::TrailingBytes);
        }
        Ok(DocIndex { trace_crc, entries })
    }

    /// Checks the sidecar against the trace: same CRC, entries contiguous from step 0 and
    /// covering exactly `step_count` steps, unique non-empty ids.
    pub fn validate(&self, step_count: u64, trace_crc: u32) -> Result<(), TraceError> {
        if self.trace_crc != trace_crc {
            return Err(TraceError::BadChecksum);
        }
        let (mut next, mut seen) = (0u64, BTreeSet::new());
        for e in &self.entries {
            if e.doc_id.is_empty() || !seen.insert(e.doc_id.as_str()) {
                return Err(bad(format!("empty or duplicate doc id `{}`", e.doc_id)));
            }
            if e.start_step != next {
                return Err(bad("doc entries not contiguous"));
            }
            next = next
                .checked_add(e.len)
                .ok_or_else(|| bad("step overflow"))?;
        }
        if next != step_count {
            return Err(bad(format!(
                "index covers {next} steps, trace has {step_count}"
            )));
        }
        Ok(())
    }

    /// Rebuilds `(doc_id, tokens)` from the trace steps (`first_token` + step tokens).
    pub fn documents(&self, steps: &[TraceStep]) -> Result<Vec<(String, Vec<u32>)>, TraceError> {
        self.entries
            .iter()
            .map(|e| {
                let (s, n) = (e.start_step as usize, e.len as usize);
                let end = s.checked_add(n).ok_or_else(|| bad("range overflow"))?;
                let part = steps.get(s..end).ok_or_else(|| bad("entry beyond trace"))?;
                let mut t = Vec::with_capacity(n + 1);
                t.push(e.first_token);
                t.extend(part.iter().map(|x| x.token));
                Ok((e.doc_id.clone(), t))
            })
            .collect()
    }
}

/// `<trace>.docs`
pub fn doc_index_path(trace: &Path) -> PathBuf {
    let mut s = trace.as_os_str().to_owned();
    s.push(".docs");
    PathBuf::from(s)
}

/// log-softmax (f64 accumulation) and the `k` largest entries, sorted by logprob descending
/// (ties by id ascending). Errors on non-finite logits.
pub fn top_k_logprobs(logits: &[f32], k: usize) -> Result<Vec<(u32, f32)>, TraceError> {
    if logits.is_empty() || logits.iter().any(|x| !x.is_finite()) {
        return Err(bad("empty or non-finite logits"));
    }
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = f64::from(m)
        + logits
            .iter()
            .map(|&x| (f64::from(x) - f64::from(m)).exp())
            .sum::<f64>()
            .ln();
    let mut v: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &x)| (i as u32, (f64::from(x) - lse) as f32))
        .collect();
    let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    let k = k.min(v.len());
    if k == 0 {
        return Err(bad("top_k is 0"));
    }
    if k < v.len() {
        v.select_nth_unstable_by(k - 1, cmp);
        v.truncate(k);
    }
    v.sort_unstable_by(cmp);
    Ok(v)
}

/// Result of a recording run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordSummary {
    pub docs: usize,
    pub steps: u64,
    pub skipped_short_docs: usize,
    pub trace_crc: u32,
}

/// Records a trace with a callback `forward_all(tokens) -> logits of every position`
/// (each position's logits are those after `tokens[..=i]`). Writes `trace` and `<trace>.docs`.
/// `header.top_k` is replaced by `top_k`. Documents shorter than 2 tokens have no step and are skipped.
pub fn record_trace_with<I, F>(
    mut forward_all: F,
    docs: I,
    top_k: u16,
    header: &TraceHeader,
    trace: &Path,
) -> Result<RecordSummary, TraceError>
where
    I: IntoIterator<Item = (String, Vec<u32>)>,
    F: FnMut(&[u32]) -> Result<Vec<Vec<f32>>, String>,
{
    let io = |e: std::io::Error| TraceError::Io(e.to_string());
    let mut h = header.clone();
    h.top_k = top_k;
    let file = std::fs::File::create(trace).map_err(io)?;
    let mut tw = TraceWriter::new(BufWriter::new(file), &h)?;
    let (mut entries, mut next, mut skipped) = (Vec::new(), 0u64, 0usize);
    let mut seen = BTreeSet::new();
    for (doc_id, tokens) in docs {
        if doc_id.is_empty() || doc_id.len() > MAX_ID || !seen.insert(doc_id.clone()) {
            return Err(bad(format!(
                "empty, too long or duplicate doc id `{doc_id}`"
            )));
        }
        if tokens.len() < 2 {
            skipped += 1;
            continue;
        }
        let logits = forward_all(&tokens).map_err(TraceError::Io)?;
        if logits.len() != tokens.len() {
            return Err(bad("forward_all returned wrong number of positions"));
        }
        for p in 1..tokens.len() {
            let topk = top_k_logprobs(&logits[p - 1], usize::from(top_k))?;
            tw.push(&TraceStep {
                token: tokens[p],
                topk,
            })?;
        }
        let len = (tokens.len() - 1) as u64;
        entries.push(DocEntry {
            doc_id,
            start_step: next,
            len,
            first_token: tokens[0],
        });
        next += len;
    }
    let mut w = tw.finish()?;
    w.flush().map_err(io)?;
    drop(w);
    let mut f = std::fs::File::open(trace).map_err(io)?;
    f.seek(SeekFrom::End(-4)).map_err(io)?;
    let mut c = [0u8; 4];
    f.read_exact(&mut c).map_err(io)?;
    let trace_crc = u32::from_le_bytes(c);
    let idx = DocIndex { trace_crc, entries };
    std::fs::write(doc_index_path(trace), idx.to_bytes()).map_err(io)?;
    Ok(RecordSummary {
        docs: idx.entries.len(),
        steps: next,
        skipped_short_docs: skipped,
        trace_crc,
    })
}

/// Records the trace of `model` (the teacher run) over `docs`; see [`record_trace_with`].
pub fn record_trace<S, I>(
    model: &DecoderModel<S>,
    docs: I,
    top_k: u16,
    header: &TraceHeader,
    trace: &Path,
) -> Result<RecordSummary, TraceError>
where
    S: ModelSource + Send + Sync,
    I: IntoIterator<Item = (String, Vec<u32>)>,
{
    record_trace_with(
        |t| {
            let mut st = model.new_state();
            model.forward_all(t, st.as_mut())
        },
        docs,
        top_k,
        header,
        trace,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read_trace;
    use cautreo_models::testutil::{SynthModel, SynthSpec};

    fn header() -> TraceHeader {
        TraceHeader {
            format_version: 1,
            teacher_weights_sha256: "a".repeat(64),
            tokenizer_sha256: "b".repeat(64),
            teacher_dtype: "f32".into(),
            top_k: 0,
            license: "MIT".into(),
        }
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("cautreo-teach-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&d);
        let _ = std::fs::remove_file(doc_index_path(&d));
        d
    }

    #[test]
    fn top_k_sorted_normalised_and_deterministic() {
        let l = [1.0f32, 3.0, 3.0, -2.0, 0.5];
        let t = top_k_logprobs(&l, 3).unwrap();
        assert_eq!(t.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 2, 0]);
        assert!(t.windows(2).all(|w| w[0].1 >= w[1].1));
        let all = top_k_logprobs(&l, 99).unwrap();
        assert_eq!(all.len(), 5);
        let s: f64 = all.iter().map(|x| f64::from(x.1).exp()).sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert!(top_k_logprobs(&[1.0, f32::NAN], 1).is_err());
    }

    #[test]
    fn index_roundtrip_and_corruption() {
        let idx = DocIndex {
            trace_crc: 7,
            entries: vec![
                DocEntry {
                    doc_id: "a".into(),
                    start_step: 0,
                    len: 3,
                    first_token: 5,
                },
                DocEntry {
                    doc_id: "b".into(),
                    start_step: 3,
                    len: 2,
                    first_token: 9,
                },
            ],
        };
        let b = idx.to_bytes();
        assert_eq!(DocIndex::from_bytes(&b).unwrap(), idx);
        idx.validate(5, 7).unwrap();
        assert!(idx.validate(6, 7).is_err());
        assert!(idx.validate(5, 8).is_err());
        for cut in 0..b.len() {
            assert!(DocIndex::from_bytes(&b[..cut]).is_err(), "cut {cut}");
        }
        let mut c = b.clone();
        c[22] ^= 1;
        assert_eq!(DocIndex::from_bytes(&c), Err(TraceError::BadChecksum));
    }

    #[test]
    fn record_recovers_documents_and_matches_model() {
        let m = DecoderModel::load(SynthModel::build(&SynthSpec::tiny("llama"))).unwrap();
        let docs = vec![
            ("d1".to_string(), vec![3u32, 17, 5, 5, 40]),
            ("short".to_string(), vec![4u32]),
            ("d2".to_string(), vec![1u32, 22, 9]),
        ];
        let p = tmp("rec");
        let sum = record_trace(&m, docs.clone(), 8, &header(), &p).unwrap();
        assert_eq!((sum.docs, sum.steps, sum.skipped_short_docs), (2, 6, 1));
        let (h, steps) = read_trace(&std::fs::read(&p).unwrap()).unwrap();
        assert_eq!(h.top_k, 8);
        let idx = DocIndex::from_bytes(&std::fs::read(doc_index_path(&p)).unwrap()).unwrap();
        idx.validate(steps.len() as u64, sum.trace_crc).unwrap();
        let back = idx.documents(&steps).unwrap();
        assert_eq!(back, vec![docs[0].clone(), docs[2].clone()]);
        // step content equals the model's own top-k for the prefix
        let mut st = m.new_state();
        let lg = m.forward_all(&docs[0].1, st.as_mut()).unwrap();
        assert_eq!(steps[1].topk, top_k_logprobs(&lg[1], 8).unwrap());
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(doc_index_path(&p));
    }

    #[test]
    fn duplicate_doc_id_rejected() {
        let p = tmp("dup");
        let r = record_trace_with(
            |t| Ok(vec![vec![0.0f32, 1.0]; t.len()]),
            vec![("x".to_string(), vec![0, 1]), ("x".to_string(), vec![1, 0])],
            2,
            &header(),
            &p,
        );
        assert!(r.is_err());
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(doc_index_path(&p));
    }
}
