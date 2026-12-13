//! Hash-chained, signed audit ledger over the `Store` contract.
//!
//! Record layout (all integers little endian):
//! `prev_hash[32] | u32 len, key_id | u32 len, event | u32 len, signature`.
//! The signature covers `prev_hash | key_id | event` (the record body).
//! A record's hash is `sha256(whole record)` and is the next record's `prev_hash`.
//! Every byte of a record is therefore bound either to the signature or to the chain.
//! Dropping records from the tail is only caught by comparing against a known head
//! (`verify_head`); dropping or reordering anything else breaks the chain.
use crate::hash::sha256;
use crate::{Event, Signer, Store, Verdict};
use std::io;
use std::path::{Path, PathBuf};

/// Hash that precedes the first record.
pub const GENESIS: [u8; 32] = [0u8; 32];

/// Read-back side of a store (the `Store` contract itself only appends).
pub trait ReadableStore {
    /// All records in append order.
    fn records(&self) -> io::Result<Vec<Vec<u8>>>;
}

/// Checks a signature made by a `Signer`.
pub trait Verifier {
    fn verify(&self, key_id: &str, msg: &[u8], sig: &[u8]) -> bool;
}

fn put(out: &mut Vec<u8>, field: &[u8]) {
    out.extend_from_slice(&(field.len() as u32).to_le_bytes());
    out.extend_from_slice(field);
}

fn take<'a>(buf: &mut &'a [u8]) -> Option<&'a [u8]> {
    if buf.len() < 4 {
        return None;
    }
    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    let rest = &buf[4..];
    if rest.len() < n {
        return None;
    }
    let (field, tail) = rest.split_at(n);
    *buf = tail;
    Some(field)
}

fn verdict_byte(v: Verdict) -> u8 {
    match v {
        Verdict::Allow => 0,
        Verdict::Warn => 1,
        Verdict::Block => 2,
    }
}

/// Deterministic, serde-free encoding of an event: length-prefixed fields.
pub fn encode_event(e: &Event) -> Vec<u8> {
    let mut out = Vec::new();
    put(&mut out, e.kind.as_bytes());
    put(&mut out, e.model_sha256.as_bytes());
    put(&mut out, &[verdict_byte(e.verdict)]);
    put(&mut out, e.detail.as_bytes());
    out
}

fn body(prev: &[u8; 32], key_id: &str, event: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(32 + 8 + key_id.len() + event.len());
    b.extend_from_slice(prev);
    put(&mut b, key_id.as_bytes());
    put(&mut b, event);
    b
}

/// Builds one signed record on top of `prev`.
pub fn build_record(prev: &[u8; 32], signer: &dyn Signer, event: &Event) -> Vec<u8> {
    let ev = encode_event(event);
    let mut rec = body(prev, signer.key_id(), &ev);
    let sig = signer.sign(&rec);
    put(&mut rec, &sig);
    rec
}

/// Appends signed events to a store, keeping the hash chain.
pub struct Ledger<S: Store, G: Signer> {
    store: S,
    signer: G,
    head: [u8; 32],
}

impl<S: Store + ReadableStore, G: Signer> Ledger<S, G> {
    /// Opens a ledger, resuming the chain from the last stored record.
    pub fn open(store: S, signer: G) -> io::Result<Self> {
        let head = store
            .records()?
            .last()
            .map(|r| sha256(r))
            .unwrap_or(GENESIS);
        Ok(Self {
            store,
            signer,
            head,
        })
    }
}

impl<S: Store, G: Signer> Ledger<S, G> {
    /// Appends one event (one per request, never per token). Returns the store's index.
    pub fn append_event(&mut self, event: &Event) -> io::Result<u64> {
        let rec = build_record(&self.head, &self.signer, event);
        let idx = self.store.append(&rec)?;
        self.head = sha256(&rec);
        Ok(idx)
    }

    /// Hash of the newest record (`GENESIS` when empty).
    pub fn head(&self) -> [u8; 32] {
        self.head
    }

    pub fn store(&self) -> &S {
        &self.store
    }
}

/// Why verification failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LedgerError {
    Io(String),
    /// Record `index` is structurally malformed.
    Malformed(usize),
    /// Record `index` does not chain to its predecessor.
    BrokenChain(usize),
    /// Signature of record `index` is wrong or the key is unknown.
    BadSignature(usize),
    /// Chain is intact but its head differs from the expected one (tail removed or appended).
    HeadMismatch,
}

impl std::fmt::Display for LedgerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for LedgerError {}

/// Verifies chain and signatures of every record. Returns `(count, head hash)`.
pub fn verify(
    store: &dyn ReadableStore,
    verifier: &dyn Verifier,
) -> Result<(usize, [u8; 32]), LedgerError> {
    let records = store
        .records()
        .map_err(|e| LedgerError::Io(e.to_string()))?;
    let mut prev = GENESIS;
    for (i, rec) in records.iter().enumerate() {
        if rec.len() < 32 {
            return Err(LedgerError::Malformed(i));
        }
        if rec[..32] != prev {
            return Err(LedgerError::BrokenChain(i));
        }
        let mut rest = &rec[32..];
        let key_id = take(&mut rest).ok_or(LedgerError::Malformed(i))?;
        let _event = take(&mut rest).ok_or(LedgerError::Malformed(i))?;
        let signed_len = rec.len() - rest.len();
        let sig = take(&mut rest).ok_or(LedgerError::Malformed(i))?;
        if !rest.is_empty() {
            return Err(LedgerError::Malformed(i));
        }
        let key_id = std::str::from_utf8(key_id).map_err(|_| LedgerError::Malformed(i))?;
        if !verifier.verify(key_id, &rec[..signed_len], sig) {
            return Err(LedgerError::BadSignature(i));
        }
        prev = sha256(rec);
    }
    Ok((records.len(), prev))
}

/// Like `verify`, additionally requiring the head to equal `expected_head`
/// (detects removal of the newest records).
pub fn verify_head(
    store: &dyn ReadableStore,
    verifier: &dyn Verifier,
    expected_head: &[u8; 32],
) -> Result<usize, LedgerError> {
    let (n, head) = verify(store, verifier)?;
    if &head != expected_head {
        return Err(LedgerError::HeadMismatch);
    }
    Ok(n)
}

/// In-memory store.
#[derive(Default, Clone, Debug)]
pub struct MemStore {
    pub recs: Vec<Vec<u8>>,
}

impl Store for MemStore {
    fn append(&mut self, record: &[u8]) -> io::Result<u64> {
        self.recs.push(record.to_vec());
        Ok(self.recs.len() as u64 - 1)
    }
}

impl ReadableStore for MemStore {
    fn records(&self) -> io::Result<Vec<Vec<u8>>> {
        Ok(self.recs.clone())
    }
}

/// Append-only file of `u32 LE length | record` entries.
#[derive(Debug, Clone)]
pub struct FileStore {
    path: PathBuf,
}

impl FileStore {
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
        }
    }
}

impl Store for FileStore {
    fn append(&mut self, record: &[u8]) -> io::Result<u64> {
        use io::Write;
        let idx = self.records()?.len() as u64;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        let mut buf = Vec::with_capacity(4 + record.len());
        buf.extend_from_slice(&(record.len() as u32).to_le_bytes());
        buf.extend_from_slice(record);
        f.write_all(&buf)?;
        f.sync_data()?;
        Ok(idx)
    }
}

impl ReadableStore for FileStore {
    fn records(&self) -> io::Result<Vec<Vec<u8>>> {
        let data = match std::fs::read(&self.path) {
            Ok(d) => d,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        let mut out = Vec::new();
        let mut rest = &data[..];
        while !rest.is_empty() {
            let rec = take(&mut rest).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "truncated ledger record")
            })?;
            out.push(rec.to_vec());
        }
        Ok(out)
    }
}

/// HMAC-SHA256 (RFC 2104) over `sha2`.
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&sha256(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut inner = Vec::with_capacity(64 + msg.len());
    inner.extend(k.iter().map(|b| b ^ 0x36));
    inner.extend_from_slice(msg);
    let ih = sha256(&inner);
    let mut outer = Vec::with_capacity(96);
    outer.extend(k.iter().map(|b| b ^ 0x5c));
    outer.extend_from_slice(&ih);
    sha256(&outer)
}

/// Software signer: HMAC-SHA256 with a host-supplied key.
pub struct HmacSigner {
    key_id: String,
    key: Vec<u8>,
}

impl HmacSigner {
    pub fn new(key_id: impl Into<String>, key: &[u8]) -> Self {
        Self {
            key_id: key_id.into(),
            key: key.to_vec(),
        }
    }
}

impl Signer for HmacSigner {
    fn key_id(&self) -> &str {
        &self.key_id
    }
    fn sign(&self, msg: &[u8]) -> Vec<u8> {
        hmac_sha256(&self.key, msg).to_vec()
    }
}

impl Verifier for HmacSigner {
    fn verify(&self, key_id: &str, msg: &[u8], sig: &[u8]) -> bool {
        if key_id != self.key_id {
            return false;
        }
        let want = hmac_sha256(&self.key, msg);
        // constant-time compare
        want.len() == sig.len() && want.iter().zip(sig).fold(0u8, |a, (x, y)| a | (x ^ y)) == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::hex;

    fn ev(i: usize) -> Event {
        Event {
            kind: "request",
            model_sha256: format!("{i:064x}"),
            verdict: if i.is_multiple_of(2) {
                Verdict::Allow
            } else {
                Verdict::Warn
            },
            detail: format!("detail {i}"),
        }
    }

    fn signer() -> HmacSigner {
        HmacSigner::new("k1", b"host-supplied-secret")
    }

    fn small_ledger(n: usize) -> Ledger<MemStore, HmacSigner> {
        let mut l = Ledger::open(MemStore::default(), signer()).unwrap();
        for i in 0..n {
            l.append_event(&ev(i)).unwrap();
        }
        l
    }

    #[test]
    fn hmac_rfc4231_case1() {
        let key = [0x0bu8; 20];
        assert_eq!(
            hex(&hmac_sha256(&key, b"Hi There")),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
    }

    #[test]
    fn hmac_rfc4231_case2_and_long_key() {
        assert_eq!(
            hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        // RFC 4231 case 6: key longer than the block size
        let key = [0xaau8; 131];
        assert_eq!(
            hex(&hmac_sha256(
                &key,
                b"Test Using Larger Than Block-Size Key - Hash Key First"
            )),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn event_encoding_is_deterministic_and_length_prefixed() {
        let a = encode_event(&ev(1));
        assert_eq!(a, encode_event(&ev(1)));
        assert_ne!(a, encode_event(&ev(2)));
        assert_eq!(&a[..4], &7u32.to_le_bytes()); // "request"
    }

    #[test]
    fn empty_and_valid_ledgers_verify() {
        let l = small_ledger(0);
        assert_eq!(verify(l.store(), &signer()), Ok((0, GENESIS)));
        let l = small_ledger(5);
        let (n, head) = verify(l.store(), &signer()).unwrap();
        assert_eq!(n, 5);
        assert_eq!(head, l.head());
        assert_eq!(verify_head(l.store(), &signer(), &l.head()), Ok(5));
    }

    #[test]
    fn flipping_any_byte_of_any_record_fails() {
        let l = small_ledger(3);
        let base = l.store().recs.clone();
        let mut flips = 0;
        for r in 0..base.len() {
            for b in 0..base[r].len() {
                let mut s = MemStore { recs: base.clone() };
                s.recs[r][b] ^= 0x01;
                assert!(
                    verify(&s, &signer()).is_err(),
                    "flip record {r} byte {b} went undetected"
                );
                flips += 1;
            }
        }
        assert!(flips > 300);
    }

    #[test]
    fn removed_or_reordered_records_fail() {
        let l = small_ledger(4);
        let base = l.store().recs.clone();
        for k in 0..3 {
            // removing any non-tail record breaks the chain
            let mut s = MemStore { recs: base.clone() };
            s.recs.remove(k);
            assert!(verify(&s, &signer()).is_err(), "remove {k}");
        }
        let mut s = MemStore { recs: base.clone() };
        s.recs.swap(1, 2);
        assert!(verify(&s, &signer()).is_err());
        // tail removal needs the known head
        let mut s = MemStore { recs: base.clone() };
        s.recs.pop();
        assert!(verify(&s, &signer()).is_ok());
        assert_eq!(
            verify_head(&s, &signer(), &l.head()),
            Err(LedgerError::HeadMismatch)
        );
        // duplicate record
        let mut s = MemStore { recs: base };
        s.recs.push(s.recs[0].clone());
        assert!(verify(&s, &signer()).is_err());
    }

    #[test]
    fn wrong_key_or_key_id_fails() {
        let l = small_ledger(2);
        assert_eq!(
            verify(l.store(), &HmacSigner::new("k1", b"other")),
            Err(LedgerError::BadSignature(0))
        );
        assert!(verify(l.store(), &HmacSigner::new("k2", b"host-supplied-secret")).is_err());
    }

    #[test]
    fn file_store_roundtrip_resume_and_tamper() {
        let dir = std::env::temp_dir().join(format!("nps_ledger_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ledger.bin");
        {
            let mut l = Ledger::open(FileStore::new(&path), signer()).unwrap();
            l.append_event(&ev(0)).unwrap();
            l.append_event(&ev(1)).unwrap();
        }
        // resume in a new process-like open
        let mut l = Ledger::open(FileStore::new(&path), signer()).unwrap();
        assert_eq!(l.append_event(&ev(2)).unwrap(), 2);
        let fs = FileStore::new(&path);
        assert_eq!(verify(&fs, &signer()).unwrap().0, 3);

        let original = std::fs::read(&path).unwrap();
        for i in 0..original.len() {
            let mut d = original.clone();
            d[i] ^= 0x80;
            std::fs::write(&path, &d).unwrap();
            assert!(verify(&fs, &signer()).is_err(), "file byte {i}");
        }
        // truncated file
        std::fs::write(&path, &original[..original.len() - 1]).unwrap();
        assert!(verify(&fs, &signer()).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
