//! Binary trace writer/reader. Spec: docs/specs/TRACE_FORMAT.md.
use crate::{TraceHeader, TraceStep};
use std::io::{Read, Write};

pub const MAGIC: [u8; 4] = *b"CTRC";
/// Licences whose outputs may be shared and used to improve other models.
pub const ALLOWED_LICENSES: [&str; 2] = ["Apache-2.0", "MIT"];
/// Hard cap on a header string (bytes).
const MAX_STR: usize = 256;
/// `k` value of the end record.
const END_K: u16 = u16::MAX;

#[derive(Debug, PartialEq)]
pub enum TraceError {
    Io(String),
    Truncated,
    BadMagic,
    UnsupportedVersion(u32),
    BadChecksum,
    BadHeader(String),
    BadStep(String),
    UnknownLicense(String),
    ShaMismatch(&'static str),
    TrailingBytes,
}

impl std::fmt::Display for TraceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for TraceError {}

/// CRC-32 (IEEE, reflected, poly 0xEDB88320), bitwise.
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = Crc::new();
    c.update(data);
    c.finish()
}

struct Crc(u32);
impl Crc {
    fn new() -> Self {
        Crc(0xFFFF_FFFF)
    }
    fn update(&mut self, data: &[u8]) {
        for &b in data {
            self.0 ^= b as u32;
            for _ in 0..8 {
                let m = (self.0 & 1).wrapping_neg();
                self.0 = (self.0 >> 1) ^ (0xEDB8_8320 & m);
            }
        }
    }
    fn finish(&self) -> u32 {
        !self.0
    }
}

/// Bytes per step record for `k` entries: token u32 + k u16 + k * (id u32 + logprob f32).
pub fn size_per_token(k: usize) -> usize {
    6 + 8 * k
}

fn is_sha(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn validate_header(h: &TraceHeader) -> Result<(), TraceError> {
    if h.format_version != 1 {
        return Err(TraceError::UnsupportedVersion(h.format_version));
    }
    if !is_sha(&h.teacher_weights_sha256) {
        return Err(TraceError::BadHeader(
            "weights sha not 64 lowercase hex".into(),
        ));
    }
    if !is_sha(&h.tokenizer_sha256) {
        return Err(TraceError::BadHeader(
            "tokenizer sha not 64 lowercase hex".into(),
        ));
    }
    if h.teacher_dtype.is_empty() || h.teacher_dtype.len() > MAX_STR {
        return Err(TraceError::BadHeader("dtype empty or too long".into()));
    }
    if h.top_k == 0 || h.top_k == END_K {
        return Err(TraceError::BadHeader("top_k out of range".into()));
    }
    if !ALLOWED_LICENSES.contains(&h.license.as_str()) {
        return Err(TraceError::UnknownLicense(
            h.license.chars().take(64).collect(),
        ));
    }
    Ok(())
}

fn validate_step(top_k: u16, s: &TraceStep) -> Result<(), TraceError> {
    if s.topk.len() > top_k as usize {
        return Err(TraceError::BadStep("k > top_k".into()));
    }
    let mut prev = f32::INFINITY;
    for &(_, lp) in &s.topk {
        if lp.is_nan() || lp.is_infinite() {
            return Err(TraceError::BadStep("non-finite logprob".into()));
        }
        if lp > prev {
            return Err(TraceError::BadStep("logprobs not sorted descending".into()));
        }
        prev = lp;
    }
    Ok(())
}

/// Streaming writer: `new` writes the header, `push` one step, `finish` writes the footer.
pub struct TraceWriter<W: Write> {
    w: W,
    top_k: u16,
    crc: Crc,
    count: u64,
}

impl<W: Write> TraceWriter<W> {
    pub fn new(w: W, header: &TraceHeader) -> Result<Self, TraceError> {
        validate_header(header)?;
        let mut me = TraceWriter {
            w,
            top_k: header.top_k,
            crc: Crc::new(),
            count: 0,
        };
        let mut buf = Vec::new();
        buf.extend_from_slice(&MAGIC);
        buf.extend_from_slice(&header.format_version.to_le_bytes());
        for s in [
            &header.teacher_weights_sha256,
            &header.tokenizer_sha256,
            &header.teacher_dtype,
            &header.license,
        ] {
            buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        buf.extend_from_slice(&header.top_k.to_le_bytes());
        me.emit(&buf)?;
        Ok(me)
    }

    fn emit(&mut self, b: &[u8]) -> Result<(), TraceError> {
        self.crc.update(b);
        self.w
            .write_all(b)
            .map_err(|e| TraceError::Io(e.to_string()))
    }

    pub fn push(&mut self, step: &TraceStep) -> Result<(), TraceError> {
        validate_step(self.top_k, step)?;
        let mut buf = Vec::with_capacity(size_per_token(step.topk.len()));
        buf.extend_from_slice(&step.token.to_le_bytes());
        buf.extend_from_slice(&(step.topk.len() as u16).to_le_bytes());
        for &(id, lp) in &step.topk {
            buf.extend_from_slice(&id.to_le_bytes());
            buf.extend_from_slice(&lp.to_le_bytes());
        }
        self.emit(&buf)?;
        self.count += 1;
        Ok(())
    }

    /// Writes the end record and checksum; returns the inner writer.
    pub fn finish(mut self) -> Result<W, TraceError> {
        let mut buf = Vec::with_capacity(14);
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&END_K.to_le_bytes());
        buf.extend_from_slice(&self.count.to_le_bytes());
        self.emit(&buf)?;
        let crc = self.crc.finish();
        self.w
            .write_all(&crc.to_le_bytes())
            .map_err(|e| TraceError::Io(e.to_string()))?;
        Ok(self.w)
    }
}

pub fn write_trace(
    w: impl Write,
    header: &TraceHeader,
    steps: &[TraceStep],
) -> Result<(), TraceError> {
    let mut tw = TraceWriter::new(w, header)?;
    for s in steps {
        tw.push(s)?;
    }
    tw.finish().map(|_| ())
}

/// Streaming reader. Iterate with `next_step`; the checksum is verified at the end record.
pub struct TraceReader<R: Read> {
    r: R,
    header: TraceHeader,
    crc: Crc,
    count: u64,
    done: bool,
}

fn map_io(e: std::io::Error) -> TraceError {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        TraceError::Truncated
    } else {
        TraceError::Io(e.to_string())
    }
}

fn read_exact<R: Read>(r: &mut R, crc: &mut Crc, buf: &mut [u8]) -> Result<(), TraceError> {
    r.read_exact(buf).map_err(map_io)?;
    crc.update(buf);
    Ok(())
}

impl<R: Read> TraceReader<R> {
    pub fn new(mut r: R) -> Result<Self, TraceError> {
        let mut crc = Crc::new();
        let mut m = [0u8; 4];
        read_exact(&mut r, &mut crc, &mut m)?;
        if m != MAGIC {
            return Err(TraceError::BadMagic);
        }
        let mut v = [0u8; 4];
        read_exact(&mut r, &mut crc, &mut v)?;
        let format_version = u32::from_le_bytes(v);
        if format_version != 1 {
            return Err(TraceError::UnsupportedVersion(format_version));
        }
        let mut strs = Vec::with_capacity(4);
        for _ in 0..4 {
            let mut l = [0u8; 2];
            read_exact(&mut r, &mut crc, &mut l)?;
            let n = u16::from_le_bytes(l) as usize;
            if n > MAX_STR {
                return Err(TraceError::BadHeader("string too long".into()));
            }
            let mut b = vec![0u8; n];
            read_exact(&mut r, &mut crc, &mut b)?;
            strs.push(
                String::from_utf8(b).map_err(|_| TraceError::BadHeader("invalid utf-8".into()))?,
            );
        }
        let mut k = [0u8; 2];
        read_exact(&mut r, &mut crc, &mut k)?;
        let mut it = strs.into_iter();
        let header = TraceHeader {
            format_version,
            teacher_weights_sha256: it.next().unwrap_or_default(),
            tokenizer_sha256: it.next().unwrap_or_default(),
            teacher_dtype: it.next().unwrap_or_default(),
            license: it.next().unwrap_or_default(),
            top_k: u16::from_le_bytes(k),
        };
        validate_header(&header)?;
        Ok(TraceReader {
            r,
            header,
            crc,
            count: 0,
            done: false,
        })
    }

    pub fn header(&self) -> &TraceHeader {
        &self.header
    }

    /// Next step, or `None` after a valid end record + checksum.
    pub fn next_step(&mut self) -> Result<Option<TraceStep>, TraceError> {
        if self.done {
            return Ok(None);
        }
        let mut h = [0u8; 6];
        read_exact(&mut self.r, &mut self.crc, &mut h)?;
        let token = u32::from_le_bytes([h[0], h[1], h[2], h[3]]);
        let k = u16::from_le_bytes([h[4], h[5]]);
        if k == END_K {
            let mut c = [0u8; 8];
            read_exact(&mut self.r, &mut self.crc, &mut c)?;
            if token != 0 || u64::from_le_bytes(c) != self.count {
                return Err(TraceError::BadStep("bad end record".into()));
            }
            let expect = self.crc.finish();
            let mut f = [0u8; 4];
            self.r.read_exact(&mut f).map_err(map_io)?;
            if u32::from_le_bytes(f) != expect {
                return Err(TraceError::BadChecksum);
            }
            self.done = true;
            return Ok(None);
        }
        if k > self.header.top_k {
            return Err(TraceError::BadStep("k > top_k".into()));
        }
        let mut body = vec![0u8; 8 * k as usize]; // k <= top_k < 65535: at most 512 KiB
        read_exact(&mut self.r, &mut self.crc, &mut body)?;
        let topk = body
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                (
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                )
            })
            .collect();
        let step = TraceStep { token, topk };
        validate_step(self.header.top_k, &step)?;
        self.count += 1;
        Ok(Some(step))
    }
}

pub fn read_trace(bytes: &[u8]) -> Result<(TraceHeader, Vec<TraceStep>), TraceError> {
    let mut cur = bytes;
    let mut rd = TraceReader::new(&mut cur)?;
    let header = rd.header().clone();
    // each step needs at least 6 bytes, so this bound cannot over-allocate
    let mut steps = Vec::with_capacity((bytes.len() / 6).min(1 << 20));
    while let Some(s) = rd.next_step()? {
        steps.push(s);
    }
    drop(rd);
    if !cur.is_empty() {
        return Err(TraceError::TrailingBytes);
    }
    Ok((header, steps))
}

/// A trace is usable only if it was recorded against exactly the local weights and tokenizer.
pub fn accept(
    header: &TraceHeader,
    local_weights_sha: &str,
    local_tokenizer_sha: &str,
) -> Result<(), TraceError> {
    validate_header(header)?;
    if header.teacher_weights_sha256 != local_weights_sha {
        return Err(TraceError::ShaMismatch("weights"));
    }
    if header.tokenizer_sha256 != local_tokenizer_sha {
        return Err(TraceError::ShaMismatch("tokenizer"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hdr() -> TraceHeader {
        TraceHeader {
            format_version: 1,
            teacher_weights_sha256: "a".repeat(64),
            tokenizer_sha256: "b".repeat(64),
            teacher_dtype: "bf16".into(),
            top_k: 4,
            license: "Apache-2.0".into(),
        }
    }
    fn steps() -> Vec<TraceStep> {
        vec![
            TraceStep {
                token: 7,
                topk: vec![(7, -0.1), (3, -2.0), (9, -3.5)],
            },
            TraceStep {
                token: 1,
                topk: vec![(1, -0.5), (2, -0.5), (4, -5.0), (5, -9.0)],
            },
            TraceStep {
                token: 2,
                topk: vec![],
            },
        ]
    }
    fn encode(h: &TraceHeader, s: &[TraceStep]) -> Vec<u8> {
        let mut v = Vec::new();
        write_trace(&mut v, h, s).unwrap();
        v
    }

    #[test]
    fn crc_known_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn roundtrip() {
        let v = encode(&hdr(), &steps());
        let (h, s) = read_trace(&v).unwrap();
        assert_eq!(h, hdr());
        assert_eq!(s, steps());
    }

    #[test]
    fn streaming_roundtrip() {
        let mut tw = TraceWriter::new(Vec::new(), &hdr()).unwrap();
        for s in steps() {
            tw.push(&s).unwrap();
        }
        let v = tw.finish().unwrap();
        assert_eq!(v, encode(&hdr(), &steps()));
        let mut rd = TraceReader::new(&v[..]).unwrap();
        let mut n = 0;
        while rd.next_step().unwrap().is_some() {
            n += 1;
        }
        assert_eq!(n, 3);
        assert!(rd.next_step().unwrap().is_none());
    }

    #[test]
    fn size_formula_matches() {
        let h = hdr();
        let base = encode(&h, &[]).len();
        let one = TraceStep {
            token: 1,
            topk: (0..4).map(|i| (i, -(i as f32))).collect(),
        };
        let two = encode(&h, &[one.clone(), one]).len();
        assert_eq!(two - base, 2 * size_per_token(4));
    }

    #[test]
    fn truncation_at_every_offset_errs() {
        let v = encode(&hdr(), &steps());
        for n in 0..v.len() {
            assert!(read_trace(&v[..n]).is_err(), "prefix {n} accepted");
        }
    }

    #[test]
    fn every_single_byte_flip_errs() {
        let v = encode(&hdr(), &steps());
        for i in 0..v.len() {
            let mut b = v.clone();
            b[i] ^= 0x40;
            assert!(read_trace(&b).is_err(), "flip at {i} accepted");
        }
    }

    #[test]
    fn trailing_bytes_rejected() {
        let mut v = encode(&hdr(), &steps());
        v.push(0);
        assert_eq!(read_trace(&v), Err(TraceError::TrailingBytes));
    }

    #[test]
    fn bad_magic() {
        let mut v = encode(&hdr(), &steps());
        v[0] = b'X';
        assert_eq!(read_trace(&v), Err(TraceError::BadMagic));
    }

    #[test]
    fn bad_checksum() {
        let mut v = encode(&hdr(), &steps());
        let n = v.len();
        v[n - 1] ^= 1;
        assert_eq!(read_trace(&v), Err(TraceError::BadChecksum));
    }

    #[test]
    fn writer_rejects_invalid_steps() {
        let h = hdr();
        let too_many = TraceStep {
            token: 0,
            topk: (0..5).map(|i| (i, -(i as f32))).collect(),
        };
        assert!(write_trace(Vec::new(), &h, &[too_many]).is_err());
        let nan = TraceStep {
            token: 0,
            topk: vec![(1, f32::NAN)],
        };
        assert!(write_trace(Vec::new(), &h, &[nan]).is_err());
        let unsorted = TraceStep {
            token: 0,
            topk: vec![(1, -2.0), (2, -1.0)],
        };
        assert!(write_trace(Vec::new(), &h, &[unsorted]).is_err());
    }

    /// Re-seal a hand-built body with a valid checksum so only the targeted check can fail.
    fn seal(mut body: Vec<u8>) -> Vec<u8> {
        let c = crc32(&body);
        body.extend_from_slice(&c.to_le_bytes());
        body
    }

    #[test]
    fn reader_rejects_k_gt_topk_nan_unsorted_with_valid_crc() {
        let good = encode(&hdr(), &[]);
        let head = good[..good.len() - 14 - 4].to_vec(); // header only
        let end = |count: u64| {
            let mut e = 0u32.to_le_bytes().to_vec();
            e.extend_from_slice(&END_K.to_le_bytes());
            e.extend_from_slice(&count.to_le_bytes());
            e
        };
        let step = |k: u16, lps: &[f32]| {
            let mut s = 1u32.to_le_bytes().to_vec();
            s.extend_from_slice(&k.to_le_bytes());
            for (i, lp) in lps.iter().enumerate() {
                s.extend_from_slice(&(i as u32).to_le_bytes());
                s.extend_from_slice(&lp.to_le_bytes());
            }
            s
        };
        let build = |s: Vec<u8>| {
            let mut b = head.clone();
            b.extend(s);
            b.extend(end(1));
            seal(b)
        };
        // sanity: a valid hand-built one passes
        assert!(read_trace(&build(step(2, &[-1.0, -2.0]))).is_ok());
        let e = read_trace(&build(step(5, &[-1.0; 5]))).unwrap_err();
        assert_eq!(e, TraceError::BadStep("k > top_k".into()));
        assert!(read_trace(&build(step(2, &[-1.0, f32::NAN]))).is_err());
        assert!(read_trace(&build(step(2, &[-2.0, -1.0]))).is_err());
    }

    #[test]
    fn absurd_counts_do_not_allocate() {
        // header claims a max-size string; body ends immediately
        let mut b = MAGIC.to_vec();
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&u16::MAX.to_le_bytes());
        assert!(read_trace(&b).is_err());
        // valid header with top_k = 65534, step claims k = 65534 but has no data
        let mut h = hdr();
        h.top_k = u16::MAX - 1;
        let good = encode(&h, &[]);
        let mut b = good[..good.len() - 18].to_vec();
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&(u16::MAX - 1).to_le_bytes());
        assert_eq!(read_trace(&b), Err(TraceError::Truncated));
    }

    #[test]
    fn header_validation() {
        let mut h = hdr();
        h.license = "GPL-3.0".into();
        assert!(matches!(
            write_trace(Vec::new(), &h, &[]),
            Err(TraceError::UnknownLicense(_))
        ));
        h.license = "MIT".into();
        assert!(write_trace(Vec::new(), &h, &[]).is_ok());
        for bad in [
            "A".repeat(64),
            "a".repeat(63),
            "g".repeat(64),
            String::new(),
        ] {
            let mut h = hdr();
            h.teacher_weights_sha256 = bad.clone();
            assert!(write_trace(Vec::new(), &h, &[]).is_err());
            let mut h = hdr();
            h.tokenizer_sha256 = bad;
            assert!(write_trace(Vec::new(), &h, &[]).is_err());
        }
    }

    #[test]
    fn unknown_licence_in_file_rejected() {
        let v = encode(&hdr(), &[]);
        // patch "Apache-2.0" -> "Apache-2.1" and reseal
        let pos = v.windows(10).position(|w| w == b"Apache-2.0").unwrap();
        let mut b = v[..v.len() - 4].to_vec();
        b[pos + 9] = b'1';
        assert!(matches!(
            read_trace(&seal(b)),
            Err(TraceError::UnknownLicense(_))
        ));
    }

    #[test]
    fn accept_checks_shas() {
        let h = hdr();
        let (w, t) = ("a".repeat(64), "b".repeat(64));
        assert!(accept(&h, &w, &t).is_ok());
        assert_eq!(accept(&h, &t, &t), Err(TraceError::ShaMismatch("weights")));
        assert_eq!(
            accept(&h, &w, &w),
            Err(TraceError::ShaMismatch("tokenizer"))
        );
    }

    #[test]
    fn size_numbers() {
        assert_eq!(size_per_token(8), 70);
        assert_eq!(size_per_token(16), 134);
        assert_eq!(size_per_token(32), 262);
    }
}
