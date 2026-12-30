//! GGUF v3 reader/writer. Owner: WS1.
//!
//! Layout: magic `GGUF`, u32 version (3), u64 tensor count, u64 metadata KV count, KV pairs,
//! tensor infos, padding to `general.alignment` (default 32), tensor data region.
//! All integers little-endian. Strings are u64 length + UTF-8 bytes.
//!
//! Dimension order: GGUF stores dims innermost-first; `TensorInfo::shape` is outermost-first,
//! so reader and writer reverse them.
//!
//! dtype map: GGUF type 0=F32, 1=F16, 30=BF16, 8=Q8_0. K-quants (Q4_0=2, Q4_K=12, Q5_K=13,
//! Q6_K=14) are readable through [`GgufFile::tensor_f32`] / [`GgufFile::transcode`] but are not
//! part of `ModelSource::tensors()` (the `DType` contract has no variant for them).
//!
//! Cautreo-private type id for `DType::QG { bits, group }` (not a real ggml type):
//! `QG_TYPE_BASE + bits * 256 + group` with `QG_TYPE_BASE = 0x1000` (4096), bits in 1..=8 and
//! group in {32, 64, 128}. Example: QG 4-bit group 32 = 4096 + 1024 + 32 = 5152.
//! Writer and reader are symmetric; other GGUF tools will reject these ids.

use crate::error::{FormatError, Result};
use crate::{MetaValue, ModelSource, TensorInfo};
use cautreo_tensor::{f16_to_f32, f32_to_f16, DType};
use sha2::{Digest, Sha256};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const DEFAULT_ALIGNMENT: u64 = 32;
pub const QG_TYPE_BASE: u32 = 0x1000;

const MAX_ARRAY_DEPTH: usize = 4;

// GGUF metadata value type ids.
const T_U8: u32 = 0;
const T_I8: u32 = 1;
const T_U16: u32 = 2;
const T_I16: u32 = 3;
const T_U32: u32 = 4;
const T_I32: u32 = 5;
const T_F32: u32 = 6;
const T_BOOL: u32 = 7;
const T_STR: u32 = 8;
const T_ARR: u32 = 9;
const T_U64: u32 = 10;
const T_I64: u32 = 11;
const T_F64: u32 = 12;

/// Bounds-checked little-endian cursor.
struct Cur<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn remaining(&self) -> usize {
        self.d.len() - self.p
    }
    fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(FormatError::Truncated(what));
        }
        let s = &self.d[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self, w: &'static str) -> Result<u8> {
        Ok(self.take(1, w)?[0])
    }
    fn u16(&mut self, w: &'static str) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2, w)?.try_into().unwrap()))
    }
    fn u32(&mut self, w: &'static str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4, w)?.try_into().unwrap()))
    }
    fn u64(&mut self, w: &'static str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8, w)?.try_into().unwrap()))
    }
    fn string(&mut self, w: &'static str) -> Result<String> {
        let n = self.u64(w)?;
        let n = usize::try_from(n).map_err(|_| FormatError::Invalid("string length".into()))?;
        let b = self.take(n, w)?;
        String::from_utf8(b.to_vec()).map_err(|_| FormatError::Invalid(format!("{w}: not UTF-8")))
    }
}

/// Parsed fixed header + metadata. Produced by [`parse_metadata`].
#[derive(Debug, Clone, PartialEq)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub meta: Vec<(String, MetaValue)>,
}

fn read_value(c: &mut Cur, ty: u32, depth: usize) -> Result<MetaValue> {
    Ok(match ty {
        T_U8 => MetaValue::Int(c.u8("u8")? as i64),
        T_I8 => MetaValue::Int(c.u8("i8")? as i8 as i64),
        T_U16 => MetaValue::Int(c.u16("u16")? as i64),
        T_I16 => MetaValue::Int(c.u16("i16")? as i16 as i64),
        T_U32 => MetaValue::Int(c.u32("u32")? as i64),
        T_I32 => MetaValue::Int(c.u32("i32")? as i32 as i64),
        T_U64 => {
            let v = c.u64("u64")?;
            MetaValue::Int(i64::try_from(v).map_err(|_| {
                FormatError::Unsupported("u64 metadata value above i64::MAX".into())
            })?)
        }
        T_I64 => MetaValue::Int(c.u64("i64")? as i64),
        T_F32 => MetaValue::Float(f32::from_bits(c.u32("f32")?) as f64),
        T_F64 => MetaValue::Float(f64::from_bits(c.u64("f64")?)),
        T_BOOL => match c.u8("bool")? {
            0 => MetaValue::Bool(false),
            1 => MetaValue::Bool(true),
            b => return Err(FormatError::Invalid(format!("bool byte {b}"))),
        },
        T_STR => MetaValue::Str(c.string("string")?),
        T_ARR => {
            if depth >= MAX_ARRAY_DEPTH {
                return Err(FormatError::Invalid("array nesting too deep".into()));
            }
            let et = c.u32("array type")?;
            let n = c.u64("array count")?;
            // Every element takes at least one byte, so a larger count cannot be valid.
            if n > c.remaining() as u64 {
                return Err(FormatError::Invalid(format!("array count {n} too large")));
            }
            // Long string / integer arrays (tokenizer vocab, merges, token types) are kept in
            // compact form; short ones stay `Array` for the readers that match on it.
            if n >= COMPACT_MIN && et == T_STR {
                let mut l = crate::StrList::new();
                for _ in 0..n {
                    l.push(&c.string("string")?);
                }
                return Ok(MetaValue::StrList(l));
            }
            if n >= COMPACT_MIN && matches!(et, T_U8 | T_I8 | T_U16 | T_I16 | T_U32 | T_I32 | T_I64) {
                let mut v = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    match read_value(c, et, depth + 1)? {
                        MetaValue::Int(i) => v.push(i),
                        _ => unreachable!("integer element type"),
                    }
                }
                return Ok(MetaValue::IntList { et, v });
            }
            let mut v = Vec::with_capacity(n as usize);
            for _ in 0..n {
                v.push(read_value(c, et, depth + 1)?);
            }
            MetaValue::Array(v)
        }
        t => return Err(FormatError::Invalid(format!("unknown metadata type {t}"))),
    })
}

/// Arrays at least this long are read into `StrList` / `IntList`.
const COMPACT_MIN: u64 = 1024;

fn read_header(c: &mut Cur) -> Result<GgufHeader> {
    if c.take(4, "magic")? != GGUF_MAGIC {
        return Err(FormatError::Invalid("bad magic".into()));
    }
    let version = c.u32("version")?;
    if version != GGUF_VERSION {
        return Err(FormatError::Unsupported(format!("GGUF version {version}")));
    }
    let tensor_count = c.u64("tensor count")?;
    let kv_count = c.u64("kv count")?;
    // A KV pair needs at least 8 (key len) + 4 (type) bytes; an info at least 8+4+8+4+8.
    if kv_count > (c.remaining() / 12) as u64 {
        return Err(FormatError::Invalid(format!(
            "kv count {kv_count} too large"
        )));
    }
    let mut meta: Vec<(String, MetaValue)> = Vec::with_capacity(kv_count as usize);
    for _ in 0..kv_count {
        let key = c.string("key")?;
        let ty = c.u32("value type")?;
        let v = read_value(c, ty, 0)?;
        if meta.iter().any(|(k, _)| *k == key) {
            return Err(FormatError::Invalid(format!("duplicate key {key}")));
        }
        meta.push((key, v));
    }
    Ok(GgufHeader {
        version,
        tensor_count,
        meta,
    })
}

/// Parses the header and metadata only. Returns the header and the byte offset where tensor
/// infos begin.
pub fn parse_metadata(data: &[u8]) -> Result<(GgufHeader, usize)> {
    let mut c = Cur { d: data, p: 0 };
    let h = read_header(&mut c)?;
    Ok((h, c.p))
}

/// GGUF tensor element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4_0,
    Q5_0,
    Q4K,
    Q5K,
    Q6K,
    /// Cautreo-private, see module docs.
    Qg {
        bits: u8,
        group: u8,
    },
    /// Any other id: parsed, listed, but its size is unknown so it cannot be read.
    Other(u32),
}

impl GgmlType {
    pub fn from_id(id: u32) -> Result<Self> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            6 => Self::Q5_0,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            30 => Self::BF16,
            id if (QG_TYPE_BASE..QG_TYPE_BASE + 9 * 256).contains(&id) => {
                let r = id - QG_TYPE_BASE;
                let (bits, group) = ((r / 256) as u8, (r % 256) as u8);
                if !(1..=8).contains(&bits) || !matches!(group, 32 | 64 | 128) {
                    return Err(FormatError::Invalid(format!("bad QG type id {id}")));
                }
                Self::Qg { bits, group }
            }
            id => Self::Other(id),
        })
    }

    pub fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q5_0 => 6,
            Self::Q8_0 => 8,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::BF16 => 30,
            Self::Qg { bits, group } => QG_TYPE_BASE + bits as u32 * 256 + group as u32,
            Self::Other(id) => id,
        }
    }

    /// The contract `DType`, when one exists.
    pub fn dtype(self) -> Option<DType> {
        match self {
            Self::F32 => Some(DType::F32),
            Self::F16 => Some(DType::F16),
            Self::BF16 => Some(DType::BF16),
            Self::Q8_0 => Some(DType::Q8_0),
            Self::Qg { bits, group } => Some(DType::QG { bits, group }),
            Self::Q4K => Some(DType::Q4K),
            Self::Q5K => Some(DType::Q5K),
            Self::Q6K => Some(DType::Q6K),
            Self::Q4_0 => Some(DType::Q4_0),
            Self::Q5_0 => Some(DType::Q5_0),
            Self::Other(10) => Some(DType::Q2K),
            Self::Other(19) => Some(DType::IQ1S),
            Self::Other(29) => Some(DType::IQ1M),
            Self::Other(16) => Some(DType::IQ2XXS),
            Self::Other(17) => Some(DType::IQ2XS),
            Self::Other(21) => Some(DType::IQ3S),
            Self::Other(20) => Some(DType::IQ4NL),
            Self::Other(23) => Some(DType::IQ4XS),
            Self::Other(41) => Some(DType::Q1_0),
            Self::Other(24) => Some(DType::I8),
            Self::Other(id @ 208..=499) => Some(DType::Ben(id as u16 - 200)),
            _ => None,
        }
    }

    pub fn from_dtype(d: DType) -> Self {
        match d {
            DType::F32 => Self::F32,
            DType::F16 => Self::F16,
            DType::BF16 => Self::BF16,
            DType::Q8_0 => Self::Q8_0,
            DType::QG { bits, group } => Self::Qg { bits, group },
            DType::Q4K => Self::Q4K,
            DType::Q5K => Self::Q5K,
            DType::Q6K => Self::Q6K,
            DType::Q4_0 => Self::Q4_0,
            DType::Q5_0 => Self::Q5_0,
            DType::Q2K => Self::Other(10),
            DType::IQ1S => Self::Other(19),
            DType::IQ1M => Self::Other(29),
            DType::IQ2XXS => Self::Other(16),
            DType::IQ2XS => Self::Other(17),
            DType::IQ3S => Self::Other(21),
            DType::IQ4NL => Self::Other(20),
            DType::IQ4XS => Self::Other(23),
            DType::Q1_0 => Self::Other(41),
            DType::I8 => Self::Other(24),
            DType::Ben(s) => Self::Other(200 + s as u32),
            // in-memory layouts, never written to a file
            DType::EX2 | DType::EX3A | DType::EX3B | DType::EX3C | DType::ET3 | DType::EG8 | DType::EG9 | DType::ED4 | DType::ED5 => Self::Other(u32::MAX),
        }
    }

    /// (elements per block, bytes per block); `None` for unknown types.
    pub fn block(self) -> Option<(usize, usize)> {
        match self {
            Self::Q4_0 => Some((32, 18)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            // Q3_K: size only (raw reads), no compute type
            Self::Other(11) => Some((256, 110)),
            Self::Other(_) => self.dtype().map(|d| (d.block_elems(), d.block_bytes())),
            t => t.dtype().map(|d| (d.block_elems(), d.block_bytes())),
        }
    }
}

/// One tensor entry of a GGUF file, any type.
#[derive(Clone, Debug, PartialEq)]
pub struct GgufTensor {
    pub name: String,
    pub ggml_type: GgmlType,
    /// Outermost dimension first.
    pub shape: Vec<usize>,
    /// Offset inside the data region of file part [`GgufTensor::part`].
    pub offset: u64,
    /// Byte length (0 for `GgmlType::Other`).
    pub len: u64,
    /// Index of the GGUF part that holds these bytes (0 for a single-file model).
    pub part: usize,
}

impl GgufTensor {
    pub fn n_elems(&self) -> usize {
        self.shape.iter().product()
    }
}

fn read_tensor_info(c: &mut Cur) -> Result<GgufTensor> {
    let name = c.string("tensor name")?;
    let nd = c.u32("n_dims")?;
    if nd == 0 || nd > 8 {
        return Err(FormatError::Invalid(format!("tensor {name}: n_dims {nd}")));
    }
    let mut shape = Vec::with_capacity(nd as usize);
    for _ in 0..nd {
        let d = usize::try_from(c.u64("dim")?)
            .map_err(|_| FormatError::Invalid(format!("tensor {name}: dim too large")))?;
        shape.push(d);
    }
    shape.reverse(); // GGUF is innermost-first
    // Some quantizers pad every tensor to 4 dims, so the extra unit dims show up as leading 1s
    // here. Drop them so a 2-D matrix is `[rows, cols]` and a vector is `[n]`. Only for 4-dim
    // entries: a real `[1, n]` matrix written with n_dims = 2 keeps its shape.
    if nd == 4 {
        while shape.len() > 1 && shape.first() == Some(&1) {
            shape.remove(0);
        }
    }
    let ggml_type = GgmlType::from_id(c.u32("tensor type")?)?;
    let offset = c.u64("tensor offset")?;
    let len = match ggml_type.block() {
        None => 0,
        Some((be, bb)) => {
            let inner = *shape.last().unwrap();
            if inner % be != 0 {
                return Err(FormatError::Invalid(format!(
                    "tensor {name}: innermost dim {inner} not a multiple of block {be}"
                )));
            }
            let n = shape
                .iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or_else(|| FormatError::Invalid(format!("tensor {name}: element overflow")))?;
            (n / be)
                .checked_mul(bb)
                .ok_or_else(|| FormatError::Invalid(format!("tensor {name}: size overflow")))?
                as u64
        }
    };
    Ok(GgufTensor {
        name,
        ggml_type,
        shape,
        offset,
        len,
        part: 0,
    })
}

/// A parsed GGUF file held in memory.
/// File bytes: owned (tests, in-memory parse) or a read-only mapping of the file
/// (CaCo patch: weights stay in the page cache instead of anonymous RAM).
enum Bytes {
    Owned(Vec<u8>),
    #[cfg(unix)]
    Mapped { ptr: *const u8, len: usize },
    #[cfg(windows)]
    MappedWin { ptr: *const u8, len: usize },
}

// SAFETY: the mapping is read-only (PROT_READ, MAP_PRIVATE) and lives as long as `Bytes`.
unsafe impl Send for Bytes {}
// SAFETY: see `Send`; no interior mutability.
unsafe impl Sync for Bytes {}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Owned(v) => &v[..],
            #[cfg(unix)]
            // SAFETY: ptr/len come from a successful mmap of exactly `len` bytes.
            Bytes::Mapped { ptr, len } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
            #[cfg(windows)]
            // SAFETY: ptr/len come from a successful CreateFileMapping/MapViewOfFile of exactly
            // `len` bytes; the view lives as long as this `Bytes`.
            Bytes::MappedWin { ptr, len } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }
}

/// Read-only mapping of a file on Windows (no external crate: the three kernel32 calls are
/// declared here). Weights then stay in the page cache instead of anonymous RAM, as with the
/// unix `mmap` path.
#[cfg(windows)]
mod win {
    use super::Bytes;
    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            sa: *mut core::ffi::c_void,
            disposition: u32,
            flags: u32,
            template: *mut core::ffi::c_void,
        ) -> *mut core::ffi::c_void;
        fn CreateFileMappingW(
            file: *mut core::ffi::c_void,
            sa: *mut core::ffi::c_void,
            protect: u32,
            max_hi: u32,
            max_lo: u32,
            name: *const u16,
        ) -> *mut core::ffi::c_void;
        fn MapViewOfFile(
            map: *mut core::ffi::c_void,
            access: u32,
            off_hi: u32,
            off_lo: u32,
            len: usize,
        ) -> *mut core::ffi::c_void;
        fn UnmapViewOfFile(addr: *const core::ffi::c_void) -> i32;
        fn CloseHandle(h: *mut core::ffi::c_void) -> i32;
    }
    fn wide(p: &std::path::Path) -> Vec<u16> {
        use std::os::windows::ffi::OsStrExt;
        p.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
    }
    pub fn map_file(path: &std::path::Path) -> std::io::Result<Bytes> {
        let len = usize::try_from(
            std::fs::metadata(path)?.len(),
        )
        .map_err(|_| std::io::Error::other("file too large"))?;
        if len == 0 {
            return Ok(Bytes::Owned(Vec::new()));
        }
        let w = wide(path);
        // GENERIC_READ = 0x8000_0000, share read|write|delete = 7, OPEN_EXISTING = 3,
        // FILE_ATTRIBUTE_NORMAL = 0x80
        let f = unsafe {
            CreateFileW(w.as_ptr(), 0x8000_0000, 7, std::ptr::null_mut(), 3, 0x80, std::ptr::null_mut())
        };
        if f == usize::MAX as *mut _ {
            return Err(std::io::Error::last_os_error());
        }
        // PAGE_READONLY = 0x02
        let m = unsafe { CreateFileMappingW(f, std::ptr::null_mut(), 0x02, 0, 0, std::ptr::null()) };
        if m.is_null() {
            let e = std::io::Error::last_os_error();
            unsafe { CloseHandle(f) };
            return Err(e);
        }
        // FILE_MAP_READ = 0x0004
        let v = unsafe { MapViewOfFile(m, 0x0004, 0, 0, len) };
        // The mapping object may be closed once the view exists.
        unsafe {
            CloseHandle(m);
            CloseHandle(f);
        }
        if v.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Bytes::MappedWin { ptr: v as *const u8, len })
    }
    pub fn unmap(ptr: *const u8) {
        unsafe {
            UnmapViewOfFile(ptr as *const core::ffi::c_void);
        }
    }
}

#[cfg(windows)]
impl Drop for Bytes {
    fn drop(&mut self) {
        if let Bytes::MappedWin { ptr, .. } = *self {
            win::unmap(ptr);
        }
    }
}

#[cfg(unix)]
impl Drop for Bytes {
    fn drop(&mut self) {
        if let Bytes::Mapped { ptr, len } = *self {
            // SAFETY: unmapping the region mapped in `map_file`; nothing borrows it any more.
            unsafe {
                libc::munmap(ptr as *mut libc::c_void, len);
            }
        }
    }
}

/// Private read-only mapping, lazy by default: pages that are never read (most rows of the
/// token embedding) are never mapped, which keeps the resident size down. Measured on a 4B
/// Q4_K model, filling the page tables at load (`CAUTREO_MMAP_POPULATE=1`, llama.cpp's
/// default) gave no measurable prefill gain and ~70 MB more resident.
#[cfg(unix)]
fn map_flags() -> libc::c_int {
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("CAUTREO_MMAP_POPULATE").is_some_and(|v| v == "1") {
            return libc::MAP_PRIVATE | libc::MAP_POPULATE;
        }
    }
    libc::MAP_PRIVATE
}

#[cfg(unix)]
fn map_file(path: &std::path::Path) -> std::io::Result<Bytes> {
    use std::os::unix::io::AsRawFd;
    let f = std::fs::File::open(path)?;
    let len = usize::try_from(f.metadata()?.len())
        .map_err(|_| std::io::Error::other("file too large"))?;
    if len == 0 {
        return Ok(Bytes::Owned(Vec::new()));
    }
    // SAFETY: fresh read-only private mapping of an open file descriptor; checked below.
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            map_flags(),
            f.as_raw_fd(),
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return Err(std::io::Error::last_os_error());
    }
    Ok(Bytes::Mapped {
        ptr: p as *const u8,
        len,
    })
}

/// A read-only mapped file, e.g. a compressed embedding table next to the model.
pub struct FileMap(Bytes);

impl FileMap {
    pub fn open(path: &std::path::Path) -> std::io::Result<Self> {
        #[cfg(windows)]
        return win::map_file(path).map(Self);
        #[cfg(unix)]
        return map_file(path).map(Self);
        #[cfg(not(any(unix, windows)))]
        std::fs::read(path).map(|b| Self(Bytes::Owned(b)))
    }
}
impl std::ops::Deref for FileMap {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

/// One file part of a GGUF model: the mapped bytes and the start of its data region.
struct Part {
    data: Bytes,
    data_start: usize,
}

/// Parses `stem-00001-of-00002.gguf` into `(stem, digit width, 1-based index, count)`.
/// `None` when the file name is not a split part name.
fn split_name(path: &std::path::Path) -> Option<(String, usize, usize, usize)> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf")?;
    let (head, count_s) = stem.rsplit_once("-of-")?;
    let (stem, idx_s) = head.rsplit_once('-')?;
    let digits = idx_s.len();
    if digits == 0 || count_s.len() != digits {
        return None;
    }
    if !idx_s.bytes().all(|b| b.is_ascii_digit()) || !count_s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: usize = idx_s.parse().ok()?;
    let count: usize = count_s.parse().ok()?;
    (idx >= 1 && count >= 1 && idx <= count).then(|| (stem.to_string(), digits, idx, count))
}

pub struct GgufFile {
    header: GgufHeader,
    alignment: u64,
    /// All file parts, part 0 (the opened file) first. Single-file models have one part.
    parts: Vec<Part>,
    all: Vec<GgufTensor>,
    infos: Vec<TensorInfo>,
    /// Tensor name -> index in `all`, built for split models only.
    by_name: std::collections::HashMap<String, usize>,
    /// A7: hashed lazily, only when a caller asks (bench, parity, server); `run` never pays
    /// a full read of the weights at start-up.
    sha: std::sync::OnceLock<String>,
}

impl GgufFile {
    /// Parses a complete GGUF file. Every tensor is bounds-checked against the buffer.
    pub fn parse(data: Vec<u8>) -> Result<Self> {
        Self::parse_bytes(Bytes::Owned(data))
    }

    fn parse_bytes(data: Bytes) -> Result<Self> {
        let mut c = Cur { d: &data[..], p: 0 };
        let header = read_header(&mut c)?;
        if header.tensor_count > (c.remaining() / 32) as u64 {
            return Err(FormatError::Invalid(format!(
                "tensor count {} too large",
                header.tensor_count
            )));
        }
        let mut all: Vec<GgufTensor> = Vec::with_capacity(header.tensor_count as usize);
        for _ in 0..header.tensor_count {
            let t = read_tensor_info(&mut c)?;
            if all.iter().any(|o| o.name == t.name) {
                return Err(FormatError::Invalid(format!("duplicate tensor {}", t.name)));
            }
            all.push(t);
        }
        let alignment = match header.meta.iter().find(|(k, _)| k == "general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some((_, MetaValue::Int(a))) if *a > 0 && *a <= (1 << 30) => *a as u64,
            Some(_) => return Err(FormatError::Invalid("bad general.alignment".into())),
        };
        let data_start = (c.p as u64)
            .checked_next_multiple_of(alignment)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| FormatError::Invalid("data start overflow".into()))?;
        if data_start > data.len() {
            return Err(FormatError::Truncated("alignment padding"));
        }
        let region = (data.len() - data_start) as u64;
        for t in &all {
            let end = t.offset.checked_add(t.len).ok_or_else(|| {
                FormatError::Invalid(format!("tensor {}: offset overflow", t.name))
            })?;
            if end > region {
                return Err(FormatError::Truncated("tensor data"));
            }
        }
        let infos = all
            .iter()
            .filter_map(|t| {
                t.ggml_type.dtype().map(|dtype| TensorInfo {
                    name: t.name.clone(),
                    dtype,
                    shape: t.shape.clone(),
                    offset: t.offset,
                    len: t.len,
                })
            })
            .collect();
        Ok(Self {
            header,
            alignment,
            parts: vec![Part { data, data_start }],
            all,
            infos,
            by_name: std::collections::HashMap::new(),
            sha: std::sync::OnceLock::new(),
        })
    }

    /// Opens a GGUF file. For a split model (`name-00001-of-0000N.gguf`) every part is opened
    /// and the tensor lists are merged; each tensor's `part` says which file holds its bytes.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut g = Self::open_one(path)?;
        if let Some((prefix, digits, idx, count)) = split_name(path) {
            if count > 1 {
                if idx != 1 {
                    return Err(FormatError::Invalid(format!(
                        "split model: open part 1 (-00001-of-{count:0digits$}) instead"
                    )));
                }
                for i in 2..=count {
                    let p = path
                        .with_file_name(format!("{prefix}-{i:0digits$}-of-{count:0digits$}.gguf"));
                    let mut o = Self::open_one(&p)
                        .map_err(|e| FormatError::Invalid(format!("split part {i}: {e}")))?;
                    let part = g.parts.len();
                    for t in &mut o.all {
                        t.part = part;
                        if g.all.iter().any(|x| x.name == t.name) {
                            return Err(FormatError::Invalid(format!(
                                "duplicate tensor {} in split part {i}",
                                t.name
                            )));
                        }
                    }
                    for t in &o.all {
                        if let Some(dtype) = t.ggml_type.dtype() {
                            g.infos.push(TensorInfo {
                                name: t.name.clone(),
                                dtype,
                                shape: t.shape.clone(),
                                offset: t.offset,
                                len: t.len,
                            });
                        }
                    }
                    let Part { data, data_start } = o.parts.remove(0);
                    g.all.extend(o.all);
                    g.parts.push(Part { data, data_start });
                }
                g.by_name = g
                    .all
                    .iter()
                    .enumerate()
                    .map(|(i, t)| (t.name.clone(), i))
                    .collect();
            }
        }
        Ok(g)
    }

    fn open_one(path: &std::path::Path) -> Result<Self> {
        #[cfg(unix)]
        let data = map_file(path)
            .map_err(|e| FormatError::Invalid(format!("cannot read file: {e}")))?;
        #[cfg(windows)]
        let data = win::map_file(path)
            .map_err(|e| FormatError::Invalid(format!("cannot read file: {e}")))?;
        #[cfg(not(any(unix, windows)))]
        let data = Bytes::Owned(
            std::fs::read(path)
                .map_err(|e| FormatError::Invalid(format!("cannot read file: {e}")))?,
        );
        Self::parse_bytes(data)
    }

    pub fn version(&self) -> u32 {
        self.header.version
    }
    pub fn alignment(&self) -> u64 {
        self.alignment
    }
    /// All metadata in file order.
    pub fn metadata(&self) -> &[(String, MetaValue)] {
        &self.header.meta
    }
    /// Every tensor in file order, including types without a contract `DType`.
    pub fn all_tensors(&self) -> &[GgufTensor] {
        &self.all
    }
    pub fn find(&self, name: &str) -> Option<&GgufTensor> {
        self.all.iter().find(|t| t.name == name)
    }
    /// Number of model file parts (1 for a single-file model).
    pub fn n_parts(&self) -> usize {
        self.parts.len()
    }

    fn raw(&self, t: &GgufTensor) -> Result<&[u8]> {
        if t.ggml_type.block().is_none() {
            return Err(FormatError::Unsupported(format!(
                "tensor {}: ggml type {}",
                t.name,
                t.ggml_type.id()
            )));
        }
        let part = self
            .parts
            .get(t.part)
            .ok_or(FormatError::Truncated("tensor data"))?;
        let start = part
            .data_start
            .checked_add(usize::try_from(t.offset).map_err(|_| FormatError::Truncated("offset"))?)
            .ok_or(FormatError::Truncated("offset"))?;
        let end = start
            .checked_add(usize::try_from(t.len).map_err(|_| FormatError::Truncated("len"))?)
            .ok_or(FormatError::Truncated("len"))?;
        part.data
            .get(start..end)
            .ok_or(FormatError::Truncated("tensor data"))
    }

    /// Raw bytes of any readable tensor by name.
    pub fn tensor_raw(&self, name: &str) -> Result<&[u8]> {
        let t = self
            .find(name)
            .ok_or_else(|| FormatError::Invalid(format!("no tensor {name}")))?;
        self.raw(t)
    }

    /// Dequantises any supported tensor to f32 (flat, row-major).
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self
            .find(name)
            .ok_or_else(|| FormatError::Invalid(format!("no tensor {name}")))?;
        dequantize(t.ggml_type, self.raw(t)?, t.n_elems())
    }

    /// Transcodes a tensor to `F32` or `F16` little-endian bytes (load-time conversion of
    /// community k-quant files). Quantising into QG is the job of `cautreo-quant`.
    pub fn transcode(&self, name: &str, to: DType) -> Result<Vec<u8>> {
        let f = self.tensor_f32(name)?;
        match to {
            DType::F32 => Ok(f.iter().flat_map(|x| x.to_le_bytes()).collect()),
            DType::F16 => Ok(f
                .iter()
                .flat_map(|x| f32_to_f16(*x).to_le_bytes())
                .collect()),
            d => Err(FormatError::Unsupported(format!("transcode to {d:?}"))),
        }
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

impl ModelSource for GgufFile {
    fn tensors(&self) -> &[TensorInfo] {
        &self.infos
    }
    fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.header
            .meta
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }
    fn tensor_bytes(&self, info: &TensorInfo) -> std::io::Result<&[u8]> {
        let part = match self.by_name.get(&info.name) {
            Some(&i) => self.all[i].part,
            None => 0,
        };
        let t = GgufTensor {
            name: info.name.clone(),
            ggml_type: GgmlType::from_dtype(info.dtype),
            shape: info.shape.clone(),
            offset: info.offset,
            len: info.len,
            part,
        };
        Ok(self.raw(&t)?)
    }
    fn weights_sha256(&self) -> &str {
        self.sha.get_or_init(|| {
            let mut h = Sha256::new();
            for p in &self.parts {
                Digest::update(&mut h, &p.data[..]);
            }
            hex(&h.finalize())
        })
    }
}

/// Dequantises `n` elements of `ty` stored in `bytes` to f32. `bytes` must be exactly the
/// tensor's size. QG is not handled here (owned by `cautreo-quant`).
pub fn dequantize(ty: GgmlType, bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    let (be, bb) = ty
        .block()
        .ok_or_else(|| FormatError::Unsupported(format!("ggml type {}", ty.id())))?;
    if !n.is_multiple_of(be) || bytes.len() != n / be * bb {
        return Err(FormatError::Invalid(format!(
            "dequantize {ty:?}: {} bytes for {n} elements",
            bytes.len()
        )));
    }
    let h = |b: &[u8]| f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let mut out = Vec::with_capacity(n);
    match ty {
        GgmlType::F32 => out.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b)),
        ),
        GgmlType::F16 => out.extend(bytes.as_chunks::<2>().0.iter().map(|b| h(b))),
        GgmlType::BF16 => out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)),
        ),
        GgmlType::Q8_0 => {
            for b in bytes.chunks_exact(bb) {
                let d = h(b);
                out.extend(b[2..].iter().map(|&q| d * (q as i8) as f32));
            }
        }
        GgmlType::Q4_0 => {
            for b in bytes.chunks_exact(bb) {
                let d = h(b);
                let qs = &b[2..];
                out.extend(qs.iter().map(|&q| ((q & 0xf) as i32 - 8) as f32 * d));
                out.extend(qs.iter().map(|&q| ((q >> 4) as i32 - 8) as f32 * d));
            }
        }
        GgmlType::Q5_0 => {
            for b in bytes.chunks_exact(bb) {
                let d = h(b);
                let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
                let qs = &b[6..];
                out.extend(qs.iter().enumerate().map(|(j, &q)| {
                    let v = (q & 0xf) as u32 | (((qh >> j) << 4) & 0x10);
                    (v as i32 - 16) as f32 * d
                }));
                out.extend(qs.iter().enumerate().map(|(j, &q)| {
                    let v = (q >> 4) as u32 | ((qh >> (j + 12)) & 0x10);
                    (v as i32 - 16) as f32 * d
                }));
            }
        }
        GgmlType::Q4K | GgmlType::Q5K => {
            let five = ty == GgmlType::Q5K;
            for b in bytes.chunks_exact(bb) {
                let (d, dmin) = (h(b), h(&b[2..]));
                let sc = &b[4..16];
                let (qh, ql) = if five {
                    (&b[16..48], &b[48..176])
                } else {
                    (&b[0..0], &b[16..144])
                };
                for j in 0..4 {
                    let (s1, m1) = scale_min_k4(2 * j, sc);
                    let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                    let (d1, mn1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, mn2) = (d * s2 as f32, dmin * m2 as f32);
                    let q = &ql[32 * j..32 * j + 32];
                    for l in 0..32 {
                        let hi = if five && qh[l] & (1 << (2 * j)) != 0 {
                            16
                        } else {
                            0
                        };
                        out.push(d1 * ((q[l] & 0xf) as i32 + hi) as f32 - mn1);
                    }
                    for l in 0..32 {
                        let hi = if five && qh[l] & (2 << (2 * j)) != 0 {
                            16
                        } else {
                            0
                        };
                        out.push(d2 * ((q[l] >> 4) as i32 + hi) as f32 - mn2);
                    }
                }
            }
        }
        GgmlType::Q6K => {
            for b in bytes.chunks_exact(bb) {
                let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
                let d = h(&b[208..]);
                let base = out.len();
                out.resize(base + 256, 0.0);
                for half in 0..2 {
                    let (ql, qh, sc) = (&ql[64 * half..], &qh[32 * half..], &sc[8 * half..]);
                    let y = &mut out[base + 128 * half..];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        GgmlType::Qg { .. } | GgmlType::Other(_) => {
            let d = ty.dtype().ok_or_else(|| FormatError::Unsupported(format!("dequantize {ty:?}")))?;
            if !cautreo_tensor::iq::is_iq(d) {
                return Err(FormatError::Unsupported(format!("dequantize {ty:?}")));
            }
            out.resize(n, 0.0);
            cautreo_tensor::iq::dequant_row(d, bytes, &mut out);
        }
    }
    Ok(out)
}

/// ggml `get_scale_min_k4`: 6-bit scale and min for sub-block `j` of a K-quant super-block.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Builds GGUF v3 files. Metadata ints are written as i64, floats as f64, so a file written
/// here reads back to equal `MetaValue`s. Arrays must be homogeneous.
#[derive(Default)]
pub struct GgufWriter {
    meta: Vec<(String, MetaValue)>,
    tensors: Vec<(String, DType, Vec<usize>, Vec<u8>)>,
}

fn meta_type(v: &MetaValue) -> u32 {
    match v {
        MetaValue::Int(_) => T_I64,
        MetaValue::Float(_) => T_F64,
        MetaValue::Bool(_) => T_BOOL,
        MetaValue::Str(_) => T_STR,
        MetaValue::Array(_) | MetaValue::StrList(_) | MetaValue::IntList { .. } => T_ARR,
    }
}

fn put_str(o: &mut Vec<u8>, s: &str) {
    o.extend((s.len() as u64).to_le_bytes());
    o.extend(s.as_bytes());
}

fn put_value(o: &mut Vec<u8>, v: &MetaValue) -> Result<()> {
    match v {
        MetaValue::Int(i) => o.extend(i.to_le_bytes()),
        MetaValue::Float(f) => o.extend(f.to_le_bytes()),
        MetaValue::Bool(b) => o.push(*b as u8),
        MetaValue::Str(s) => put_str(o, s),
        MetaValue::Array(a) => {
            let et = a.first().map(meta_type).unwrap_or(T_I64);
            if a.iter().any(|x| meta_type(x) != et) {
                return Err(FormatError::Invalid("heterogeneous metadata array".into()));
            }
            o.extend(et.to_le_bytes());
            o.extend((a.len() as u64).to_le_bytes());
            for x in a {
                put_value(o, x)?;
            }
        }
        MetaValue::StrList(l) => {
            o.extend(T_STR.to_le_bytes());
            o.extend((l.len() as u64).to_le_bytes());
            for x in l.iter() {
                put_str(o, x);
            }
        }
        MetaValue::IntList { et, v } => {
            o.extend(et.to_le_bytes());
            o.extend((v.len() as u64).to_le_bytes());
            for &x in v {
                match *et {
                    T_U8 | T_I8 => o.push(x as u8),
                    T_U16 | T_I16 => o.extend((x as u16).to_le_bytes()),
                    T_U32 | T_I32 => o.extend((x as u32).to_le_bytes()),
                    _ => o.extend(x.to_le_bytes()),
                }
            }
        }
    }
    Ok(())
}

impl GgufWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a metadata entry (set `general.alignment` as `Int` to change the alignment).
    pub fn meta(&mut self, key: &str, v: MetaValue) -> &mut Self {
        self.meta.push((key.to_string(), v));
        self
    }

    /// Adds a tensor; `shape` is outermost-first and `bytes` must be exactly its size.
    pub fn tensor(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[usize],
        bytes: Vec<u8>,
    ) -> Result<&mut Self> {
        let inner = *shape
            .last()
            .ok_or_else(|| FormatError::Invalid("tensor needs at least one dim".into()))?;
        if inner % dtype.block_elems() != 0 {
            return Err(FormatError::Invalid(format!(
                "tensor {name}: innermost dim {inner} not a multiple of block {}",
                dtype.block_elems()
            )));
        }
        let n = shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| FormatError::Invalid(format!("tensor {name}: element overflow")))?;
        if dtype.bytes_for(n) != Some(bytes.len()) {
            return Err(FormatError::Invalid(format!(
                "tensor {name}: {} bytes do not match shape {shape:?} as {dtype:?}",
                bytes.len()
            )));
        }
        self.tensors
            .push((name.to_string(), dtype, shape.to_vec(), bytes));
        Ok(self)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let alignment = match self.meta.iter().find(|(k, _)| k == "general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some((_, MetaValue::Int(a))) if *a > 0 && *a <= (1 << 30) => *a as u64,
            Some(_) => return Err(FormatError::Invalid("bad general.alignment".into())),
        } as usize;
        let mut o = GGUF_MAGIC.to_vec();
        o.extend(GGUF_VERSION.to_le_bytes());
        o.extend((self.tensors.len() as u64).to_le_bytes());
        o.extend((self.meta.len() as u64).to_le_bytes());
        for (k, v) in &self.meta {
            put_str(&mut o, k);
            o.extend(meta_type(v).to_le_bytes());
            put_value(&mut o, v)?;
        }
        let mut off = 0usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for (name, dtype, shape, bytes) in &self.tensors {
            put_str(&mut o, name);
            o.extend((shape.len() as u32).to_le_bytes());
            for d in shape.iter().rev() {
                o.extend((*d as u64).to_le_bytes());
            }
            o.extend(GgmlType::from_dtype(*dtype).id().to_le_bytes());
            off = off.next_multiple_of(alignment);
            o.extend((off as u64).to_le_bytes());
            offsets.push(off);
            off += bytes.len();
        }
        o.resize(o.len().next_multiple_of(alignment), 0);
        let base = o.len();
        for ((_, _, _, bytes), off) in self.tensors.iter().zip(offsets) {
            o.resize(base + off, 0);
            o.extend(bytes);
        }
        Ok(o)
    }

    pub fn write_to(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        std::fs::write(path, self.to_bytes()?)
            .map_err(|e| FormatError::Invalid(format!("cannot write file: {e}")))
    }
}

#[cfg(test)]
pub(crate) mod testutil {
    //! Raw byte builders used by tests (independent of the production writer).
    pub fn s(out: &mut Vec<u8>, v: &str) {
        out.extend((v.len() as u64).to_le_bytes());
        out.extend(v.as_bytes());
    }
    /// Builds a complete GGUF file by hand: `align` is written as general.alignment unless 32
    /// and absent. Tensors are `(name, dims innermost-first, type id, bytes)`.
    pub fn raw_file(align: Option<u32>, tensors: &[(&str, Vec<u64>, u32, Vec<u8>)]) -> Vec<u8> {
        let a = align.unwrap_or(32) as usize;
        let mut o = header(tensors.len() as u64, align.is_some() as u64);
        if let Some(al) = align {
            s(&mut o, "general.alignment");
            o.extend(4u32.to_le_bytes());
            o.extend(al.to_le_bytes());
        }
        let mut off = 0u64;
        let mut offs = Vec::new();
        for (name, dims, ty, bytes) in tensors {
            s(&mut o, name);
            o.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                o.extend(d.to_le_bytes());
            }
            o.extend(ty.to_le_bytes());
            off = off.div_ceil(a as u64) * a as u64;
            o.extend(off.to_le_bytes());
            offs.push(off);
            off += bytes.len() as u64;
        }
        o.resize(o.len().div_ceil(a) * a, 0);
        let base = o.len();
        for ((_, _, _, bytes), off) in tensors.iter().zip(offs) {
            o.resize(base + off as usize, 0);
            o.extend(bytes);
        }
        o
    }
    pub fn header(tensors: u64, kvs: u64) -> Vec<u8> {
        let mut o = b"GGUF".to_vec();
        o.extend(3u32.to_le_bytes());
        o.extend(tensors.to_le_bytes());
        o.extend(kvs.to_le_bytes());
        o
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::*;
    use super::*;

    fn kv(o: &mut Vec<u8>, key: &str, ty: u32, val: &[u8]) {
        s(o, key);
        o.extend(ty.to_le_bytes());
        o.extend(val);
    }

    #[test]
    fn parses_all_scalar_types() {
        let mut o = header(0, 12);
        kv(&mut o, "u8", T_U8, &[200]);
        kv(&mut o, "i8", T_I8, &[0xff]);
        kv(&mut o, "u16", T_U16, &65535u16.to_le_bytes());
        kv(&mut o, "i16", T_I16, &(-2i16).to_le_bytes());
        kv(&mut o, "u32", T_U32, &4_000_000_000u32.to_le_bytes());
        kv(&mut o, "i32", T_I32, &(-5i32).to_le_bytes());
        kv(&mut o, "f32", T_F32, &1.5f32.to_le_bytes());
        kv(&mut o, "bool", T_BOOL, &[1]);
        let mut st = Vec::new();
        s(&mut st, "héllo");
        kv(&mut o, "str", T_STR, &st);
        kv(&mut o, "u64", T_U64, &42u64.to_le_bytes());
        kv(&mut o, "i64", T_I64, &(-7i64).to_le_bytes());
        kv(&mut o, "f64", T_F64, &(-0.25f64).to_le_bytes());
        let (h, pos) = parse_metadata(&o).unwrap();
        assert_eq!(pos, o.len());
        let get = |k: &str| h.meta.iter().find(|(n, _)| n == k).unwrap().1.clone();
        assert_eq!(get("u8"), MetaValue::Int(200));
        assert_eq!(get("i8"), MetaValue::Int(-1));
        assert_eq!(get("u16"), MetaValue::Int(65535));
        assert_eq!(get("i16"), MetaValue::Int(-2));
        assert_eq!(get("u32"), MetaValue::Int(4_000_000_000));
        assert_eq!(get("i32"), MetaValue::Int(-5));
        assert_eq!(get("f32"), MetaValue::Float(1.5));
        assert_eq!(get("bool"), MetaValue::Bool(true));
        assert_eq!(get("str"), MetaValue::Str("héllo".into()));
        assert_eq!(get("u64"), MetaValue::Int(42));
        assert_eq!(get("i64"), MetaValue::Int(-7));
        assert_eq!(get("f64"), MetaValue::Float(-0.25));
    }

    #[test]
    fn parses_arrays_including_nested() {
        let mut o = header(0, 2);
        let mut a = Vec::new();
        a.extend(T_STR.to_le_bytes());
        a.extend(2u64.to_le_bytes());
        s(&mut a, "a");
        s(&mut a, "bc");
        kv(&mut o, "strs", T_ARR, &a);
        let mut n = Vec::new();
        n.extend(T_ARR.to_le_bytes());
        n.extend(1u64.to_le_bytes());
        n.extend(T_U8.to_le_bytes());
        n.extend(2u64.to_le_bytes());
        n.extend([7u8, 8]);
        kv(&mut o, "nested", T_ARR, &n);
        let (h, _) = parse_metadata(&o).unwrap();
        assert_eq!(
            h.meta[0].1,
            MetaValue::Array(vec![
                MetaValue::Str("a".into()),
                MetaValue::Str("bc".into())
            ])
        );
        assert_eq!(
            h.meta[1].1,
            MetaValue::Array(vec![MetaValue::Array(vec![
                MetaValue::Int(7),
                MetaValue::Int(8)
            ])])
        );
    }

    #[test]
    fn rejects_bad_inputs() {
        assert!(parse_metadata(b"").is_err());
        assert!(parse_metadata(b"GGML\x03\0\0\0").is_err());
        let mut v2 = header(0, 0);
        v2[4] = 2;
        assert!(matches!(
            parse_metadata(&v2),
            Err(FormatError::Unsupported(_))
        ));
        // absurd kv count
        assert!(parse_metadata(&header(0, u64::MAX)).is_err());
        // absurd array count
        let mut o = header(0, 1);
        let mut a = Vec::new();
        a.extend(T_U8.to_le_bytes());
        a.extend(u64::MAX.to_le_bytes());
        kv(&mut o, "x", T_ARR, &a);
        assert!(parse_metadata(&o).is_err());
        // absurd string length
        let mut o = header(0, 1);
        o.extend(u64::MAX.to_le_bytes());
        assert!(parse_metadata(&o).is_err());
        // unknown type, bad bool, u64 overflow, duplicate key
        let mut o = header(0, 1);
        kv(&mut o, "x", 99, &[]);
        assert!(parse_metadata(&o).is_err());
        let mut o = header(0, 1);
        kv(&mut o, "x", T_BOOL, &[2]);
        assert!(parse_metadata(&o).is_err());
        let mut o = header(0, 1);
        kv(&mut o, "x", T_U64, &u64::MAX.to_le_bytes());
        assert!(parse_metadata(&o).is_err());
        let mut o = header(0, 2);
        kv(&mut o, "x", T_U8, &[1]);
        kv(&mut o, "x", T_U8, &[2]);
        assert!(parse_metadata(&o).is_err());
    }

    #[test]
    fn deep_nesting_is_rejected_not_overflowed() {
        let mut o = header(0, 1);
        s(&mut o, "x");
        for _ in 0..200 {
            o.extend(T_ARR.to_le_bytes());
            o.extend(1u64.to_le_bytes());
        }
        o.extend(T_ARR.to_le_bytes());
        assert!(parse_metadata(&o).is_err());
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn reads_tensors_alignment_and_dim_order() {
        let a: Vec<f32> = (0..6).map(|i| i as f32).collect();
        let h = vec![0x00u8, 0x3c, 0x00, 0x40]; // f16 1.0, 2.0
        let bf = vec![0x80u8, 0x3f]; // bf16 1.0
        let mut q8 = vec![0x00u8, 0x3c]; // d = 1.0
        q8.extend((0..32).map(|i| i as u8));
        let qg = vec![7u8; DType::QG { bits: 4, group: 32 }.block_bytes()];
        let qg_id = GgmlType::Qg { bits: 4, group: 32 }.id();
        for align in [None, Some(64u32), Some(8)] {
            let file = raw_file(
                align,
                &[
                    ("a", vec![3, 2], 0, f32_bytes(&a)),
                    ("h", vec![2], 1, h.clone()),
                    ("bf", vec![1], 30, bf.clone()),
                    ("q8", vec![32], 8, q8.clone()),
                    ("qg", vec![32], qg_id, qg.clone()),
                ],
            );
            let g = GgufFile::parse(file).unwrap();
            assert_eq!(g.alignment(), align.unwrap_or(32) as u64);
            let t = g.tensors();
            assert_eq!(t.len(), 5);
            assert_eq!(t[0].shape, vec![2, 3]); // reversed from [3, 2]
            assert_eq!(t[0].dtype, DType::F32);
            assert_eq!(t[3].dtype, DType::Q8_0);
            assert_eq!(t[4].dtype, DType::QG { bits: 4, group: 32 });
            assert_eq!(g.tensor_bytes(&t[0]).unwrap(), &f32_bytes(&a)[..]);
            assert_eq!(g.tensor_bytes(&t[1]).unwrap(), &h[..]);
            assert_eq!(g.tensor_bytes(&t[2]).unwrap(), &bf[..]);
            assert_eq!(g.tensor_bytes(&t[3]).unwrap(), &q8[..]);
            assert_eq!(g.tensor_bytes(&t[4]).unwrap(), &qg[..]);
            assert_eq!(g.tensor_f32("a").unwrap(), a);
            assert_eq!(g.tensor_f32("h").unwrap(), vec![1.0, 2.0]);
            assert_eq!(g.tensor_f32("bf").unwrap(), vec![1.0]);
            assert_eq!(g.tensor_f32("q8").unwrap()[5], 5.0);
            assert_eq!(g.weights_sha256().len(), 64);
            assert!(g.meta("nope").is_none());
        }
    }

    #[test]
    fn unknown_type_is_listed_but_unreadable() {
        let file = raw_file(
            None,
            &[
                ("x", vec![4], 3, vec![0; 20]),
                ("y", vec![1], 0, vec![0; 4]),
            ],
        );
        let g = GgufFile::parse(file).unwrap();
        assert_eq!(g.all_tensors().len(), 2);
        assert_eq!(g.tensors().len(), 1);
        assert!(matches!(
            g.tensor_raw("x"),
            Err(FormatError::Unsupported(_))
        ));
    }

    #[test]
    fn rejects_bad_tensor_infos() {
        // data region too short
        let mut f = raw_file(None, &[("a", vec![4], 0, vec![0; 16])]);
        f.truncate(f.len() - 1);
        assert!(GgufFile::parse(f).is_err());
        // innermost dim not a block multiple
        assert!(GgufFile::parse(raw_file(None, &[("a", vec![33], 8, vec![0; 34 * 2])])).is_err());
        // huge dims overflow
        assert!(GgufFile::parse(raw_file(None, &[("a", vec![u64::MAX, 2], 0, vec![])])).is_err());
        // absurd tensor count
        let mut o = testutil::header(u64::MAX, 0);
        o.resize(64, 0);
        assert!(GgufFile::parse(o).is_err());
        // zero dims
        assert!(GgufFile::parse(raw_file(None, &[("a", vec![], 0, vec![])])).is_err());
        // duplicate names
        let d = raw_file(
            None,
            &[("a", vec![1], 0, vec![0; 4]), ("a", vec![1], 0, vec![0; 4])],
        );
        assert!(GgufFile::parse(d).is_err());
        // forged TensorInfo is bounds-checked
        let g = GgufFile::parse(raw_file(None, &[("a", vec![1], 0, vec![0; 4])])).unwrap();
        let mut bad = g.tensors()[0].clone();
        bad.offset = u64::MAX - 1;
        assert!(g.tensor_bytes(&bad).is_err());
        bad.offset = 0;
        bad.len = 1 << 40;
        assert!(g.tensor_bytes(&bad).is_err());
    }

    #[test]
    fn truncation_at_every_offset_never_panics() {
        let file = raw_file(
            Some(64),
            &[
                ("w", vec![8, 2], 0, f32_bytes(&[1.0; 16])),
                ("b", vec![32], 8, vec![1; 34]),
            ],
        );
        assert!(GgufFile::parse(file.clone()).is_ok());
        for n in 0..file.len() {
            assert!(
                GgufFile::parse(file[..n].to_vec()).is_err(),
                "truncated at {n}"
            );
        }
    }

    #[test]
    fn qg_type_ids_roundtrip_and_validate() {
        for bits in 1..=8u8 {
            for group in [32u8, 64, 128] {
                let t = GgmlType::Qg { bits, group };
                assert_eq!(GgmlType::from_id(t.id()).unwrap(), t);
            }
        }
        assert!(GgmlType::from_id(QG_TYPE_BASE + 4 * 256 + 33).is_err());
        assert!(GgmlType::from_id(QG_TYPE_BASE + 32).is_err());
    }

    #[test]
    fn writer_roundtrip_all_dtypes_and_meta() {
        let qg = DType::QG { bits: 3, group: 64 };
        let f32s: Vec<u8> = (0..12)
            .flat_map(|i| (i as f32 * 0.5).to_le_bytes())
            .collect();
        let q8: Vec<u8> = (0..68).map(|i| i as u8).collect();
        let qgb: Vec<u8> = (0..qg.bytes_for(128).unwrap())
            .map(|i| (i * 7) as u8)
            .collect();
        let mut w = GgufWriter::new();
        w.meta("general.architecture", MetaValue::Str("llama".into()))
            .meta("n", MetaValue::Int(-3))
            .meta("x", MetaValue::Float(0.1))
            .meta("b", MetaValue::Bool(false))
            .meta(
                "toks",
                MetaValue::Array(vec![MetaValue::Str("a".into()), MetaValue::Str("".into())]),
            )
            .meta("empty", MetaValue::Array(vec![]))
            .meta("general.alignment", MetaValue::Int(64));
        w.tensor("f32", DType::F32, &[3, 4], f32s.clone()).unwrap();
        w.tensor("f16", DType::F16, &[2], vec![0, 0x3c, 0, 0x40])
            .unwrap();
        w.tensor("bf16", DType::BF16, &[1, 1], vec![0x80, 0x3f])
            .unwrap();
        w.tensor("q8", DType::Q8_0, &[2, 32], q8.clone()).unwrap();
        w.tensor("qg", qg, &[2, 64], qgb.clone()).unwrap();
        let bytes = w.to_bytes().unwrap();
        assert_eq!(&bytes[..4], b"GGUF");
        let g = GgufFile::parse(bytes).unwrap();
        assert_eq!(g.version(), 3);
        assert_eq!(g.alignment(), 64);
        assert_eq!(g.meta("n"), Some(&MetaValue::Int(-3)));
        assert_eq!(g.meta("x"), Some(&MetaValue::Float(0.1)));
        assert_eq!(g.meta("b"), Some(&MetaValue::Bool(false)));
        assert_eq!(g.meta("empty"), Some(&MetaValue::Array(vec![])));
        assert_eq!(
            g.meta("toks"),
            Some(&MetaValue::Array(vec![
                MetaValue::Str("a".into()),
                MetaValue::Str("".into())
            ]))
        );
        let t = g.tensors();
        assert_eq!(t.len(), 5);
        assert_eq!(t[0].shape, vec![3, 4]);
        assert_eq!(t[4].dtype, qg);
        assert_eq!(g.tensor_bytes(&t[0]).unwrap(), &f32s[..]);
        assert_eq!(g.tensor_bytes(&t[3]).unwrap(), &q8[..]);
        assert_eq!(g.tensor_bytes(&t[4]).unwrap(), &qgb[..]);
        assert_eq!(t[4].offset % 64, 0);
        // writing the same content twice is deterministic
        assert_eq!(w.to_bytes().unwrap(), w.to_bytes().unwrap());
    }

    #[test]
    fn writer_rejects_bad_input_and_truncation_fails() {
        let mut w = GgufWriter::new();
        assert!(w.tensor("a", DType::F32, &[2], vec![0; 4]).is_err());
        assert!(w.tensor("a", DType::F32, &[], vec![]).is_err());
        assert!(w.tensor("a", DType::Q8_0, &[33], vec![0; 34]).is_err());
        w.meta(
            "mixed",
            MetaValue::Array(vec![MetaValue::Int(1), MetaValue::Bool(true)]),
        );
        assert!(w.to_bytes().is_err());
        let mut w = GgufWriter::new();
        w.meta("general.alignment", MetaValue::Int(0));
        assert!(w.to_bytes().is_err());

        let mut w = GgufWriter::new();
        w.meta("k", MetaValue::Str("v".into()));
        w.tensor("a", DType::F32, &[4], vec![1; 16]).unwrap();
        let full = w.to_bytes().unwrap();
        for n in 0..full.len() {
            assert!(
                GgufFile::parse(full[..n].to_vec()).is_err(),
                "truncated at {n}"
            );
        }
    }

    #[test]
    fn file_roundtrip_via_disk() {
        let mut w = GgufWriter::new();
        w.tensor("a", DType::F32, &[1], vec![0, 0, 0x80, 0x3f])
            .unwrap();
        let p = std::env::temp_dir().join(format!("cautreo-w1-4-{}.gguf", std::process::id()));
        w.write_to(&p).unwrap();
        let g = GgufFile::open(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!(g.tensor_f32("a").unwrap(), vec![1.0]);
    }

    /// Tiny deterministic generator for synthetic block contents.
    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    fn pack_scales(sc: &[u8; 8], mn: &[u8; 8]) -> [u8; 12] {
        let mut q = [0u8; 12];
        for j in 0..4 {
            q[j] = sc[j] | ((sc[j + 4] >> 4) << 6);
            q[j + 4] = mn[j] | ((mn[j + 4] >> 4) << 6);
            q[j + 8] = (sc[j + 4] & 0xf) | ((mn[j + 4] & 0xf) << 4);
        }
        q
    }

    #[test]
    fn dequant_q4_0() {
        let mut blk = vec![0x00, 0x38]; // d = 0.5
        let nib: Vec<u8> = (0..32).map(|i| (i * 5 % 16) as u8).collect();
        blk.extend((0..16).map(|j| nib[j] | (nib[j + 16] << 4)));
        let out = dequantize(GgmlType::Q4_0, &blk, 32).unwrap();
        for i in 0..32 {
            assert_eq!(out[i], (nib[i] as f32 - 8.0) * 0.5, "i={i}");
        }
    }

    #[test]
    fn dequant_q5_0_matches_ggml() {
        // Two blocks with random codes; WANT comes from ggml's own Q5_0 to_float.
    const BLK: [u8; 44] = [0,32,59,175,109,27,122,145,80,57,115,233,227,230,169,184,242,130,114,96,120,3,102,161,205,204,1,112,193,110,77,182,178,136,102,31,163,224,177,244,25,36,221,252,];
    const WANT: [f32; 64] = [7.812500000e-02,7.812500000e-03,-1.250000000e-01,7.031250000e-02,2.343750000e-02,7.031250000e-02,-1.015625000e-01,-7.812500000e-02,7.031250000e-02,6.250000000e-02,1.562500000e-02,1.562500000e-02,-1.093750000e-01,0.000000000e+00,-6.250000000e-02,2.343750000e-02,5.468750000e-02,-5.468750000e-02,3.906250000e-02,2.343750000e-02,-7.031250000e-02,1.093750000e-01,1.093750000e-01,-1.562500000e-02,7.812500000e-02,8.593750000e-02,-7.812500000e-03,6.250000000e-02,5.468750000e-02,-7.812500000e-02,-7.031250000e-02,-1.250000000e-01,-1.054382324e-02,2.108764648e-02,-1.370697021e-01,-6.326293945e-02,1.476135254e-01,8.435058594e-02,-6.326293945e-02,-1.581573486e-01,1.370697021e-01,1.687011719e-01,-1.054382324e-02,-4.217529297e-02,7.380676270e-02,1.265258789e-01,-1.370697021e-01,-1.265258789e-01,-1.265258789e-01,1.054382324e-01,1.265258789e-01,5.271911621e-02,5.271911621e-02,8.435058594e-02,1.054382324e-01,1.581573486e-01,6.326293945e-02,2.108764648e-02,5.271911621e-02,1.054382324e-02,-1.054382324e-02,-2.108764648e-02,-1.370697021e-01,1.054382324e-02,];
        let out = dequantize(GgmlType::Q5_0, &BLK, 64).unwrap();
        assert_eq!(out, WANT);
        let k = GgmlType::Q5_0.dtype().unwrap();
        assert_eq!(k.block_bytes(), 22);
    }

    #[test]
    fn dequant_q4_k_and_q5_k() {
        let mut seed = 7u64;
        let d = 1.5f32;
        let dmin = 0.25f32;
        for five in [false, true] {
            let sc: [u8; 8] = std::array::from_fn(|_| (lcg(&mut seed) % 64) as u8);
            let mn: [u8; 8] = std::array::from_fn(|_| (lcg(&mut seed) % 64) as u8);
            let top = if five { 32 } else { 16 };
            let v: Vec<u8> = (0..256).map(|_| (lcg(&mut seed) % top) as u8).collect();
            let mut blk = Vec::new();
            blk.extend(f32_to_f16(d).to_le_bytes());
            blk.extend(f32_to_f16(dmin).to_le_bytes());
            blk.extend(pack_scales(&sc, &mn));
            if five {
                let mut qh = [0u8; 32];
                for (e, &x) in v.iter().enumerate() {
                    if x >= 16 {
                        qh[e % 32] |= 1 << (e / 32);
                    }
                }
                blk.extend(qh);
            }
            for j in 0..4 {
                for l in 0..32 {
                    blk.push((v[64 * j + l] & 15) | ((v[64 * j + 32 + l] & 15) << 4));
                }
            }
            let (ty, size) = if five {
                (GgmlType::Q5K, 176)
            } else {
                (GgmlType::Q4K, 144)
            };
            assert_eq!(blk.len(), size);
            let out = dequantize(ty, &blk, 256).unwrap();
            for e in 0..256 {
                let k = e / 32;
                let want = d * sc[k] as f32 * v[e] as f32 - dmin * mn[k] as f32;
                assert_eq!(out[e], want, "{ty:?} e={e}");
            }
        }
    }

    #[test]
    fn dequant_q6_k() {
        let mut seed = 99u64;
        let v: Vec<u8> = (0..256).map(|_| (lcg(&mut seed) % 64) as u8).collect();
        let sc: Vec<i8> = (0..16).map(|_| (lcg(&mut seed) % 41) as i8 - 20).collect();
        let (mut ql, mut qh) = ([0u8; 128], [0u8; 64]);
        for h in 0..2 {
            for l in 0..32 {
                let e = |g: usize| v[128 * h + l + 32 * g];
                ql[64 * h + l] = (e(0) & 15) | ((e(2) & 15) << 4);
                ql[64 * h + l + 32] = (e(1) & 15) | ((e(3) & 15) << 4);
                qh[32 * h + l] =
                    (e(0) >> 4) | ((e(1) >> 4) << 2) | ((e(2) >> 4) << 4) | ((e(3) >> 4) << 6);
            }
        }
        let d = 0.125f32;
        let mut blk = Vec::new();
        blk.extend(ql);
        blk.extend(qh);
        blk.extend(sc.iter().map(|&x| x as u8));
        blk.extend(f32_to_f16(d).to_le_bytes());
        assert_eq!(blk.len(), 210);
        let out = dequantize(GgmlType::Q6K, &blk, 256).unwrap();
        for e in 0..256 {
            let want = d * sc[e / 16] as f32 * (v[e] as i32 - 32) as f32;
            assert_eq!(out[e], want, "e={e}");
        }
    }

    #[test]
    fn dequant_rejects_wrong_sizes_and_types() {
        assert!(dequantize(GgmlType::Q6K, &[0; 209], 256).is_err());
        assert!(dequantize(GgmlType::Q4K, &[0; 144], 255).is_err());
        assert!(dequantize(GgmlType::Other(3), &[], 0).is_err());
        assert!(dequantize(GgmlType::Qg { bits: 4, group: 32 }, &[0; 32], 32).is_err());
    }

    #[test]
    fn kquant_tensor_in_file_transcodes_to_f16_and_f32() {
        let mut blk = vec![0x00, 0x3c]; // Q4_0, d = 1.0
        blk.extend([0x98u8; 16]); // lo nibble 8 -> 0.0, hi nibble 9 -> 1.0
        let g = GgufFile::parse(raw_file(None, &[("k", vec![32], 2, blk)])).unwrap();
        // Q4_0 is a native DType now (served in place); transcoding still works
        assert_eq!(g.tensors().len(), 1);
        assert_eq!(g.tensors()[0].dtype, DType::Q4_0);
        assert_eq!(g.all_tensors()[0].ggml_type, GgmlType::Q4_0);
        let f = g.tensor_f32("k").unwrap();
        assert_eq!(f[..16], [0.0; 16]);
        assert_eq!(f[16..], [1.0; 16]);
        let h = g.transcode("k", DType::F16).unwrap();
        assert_eq!(h.len(), 64);
        assert_eq!(&h[..2], &[0, 0]);
        assert_eq!(&h[32..34], &[0x00, 0x3c]);
        let b = g.transcode("k", DType::F32).unwrap();
        assert_eq!(&b[64..68], &1.0f32.to_le_bytes());
        assert!(g.transcode("k", DType::Q8_0).is_err());
        assert!(g.transcode("missing", DType::F32).is_err());
    }
}
