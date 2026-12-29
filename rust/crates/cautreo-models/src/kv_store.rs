//! Optional SSD/file-backed KV cache (`mmap(MAP_SHARED)` + cold-page eviction) for long contexts.
//!
//! When disabled (default: no `--kv-dir` and no `CAUTREO_KV_DIR`), [`KvBuf`] is a plain `Vec<u16>`
//! with zero overhead and identical behaviour to before. When enabled on Unix/Linux, each KV buffer
//! lives in a sparse temporary file that is unlinked immediately after creation, so even a `SIGKILL`
//! leaves zero stale files on disk. Periodically calling [`KvBuf::evict_cold`] flushes cold pages
//! and advises the kernel to drop them from RAM/page cache while keeping the recent tail hot.
use crate::attention::fk;
use std::ops::Deref;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

#[cfg(unix)]
const PAGE_SIZE: usize = 4096;
#[cfg(unix)]
const INIT_BYTES: usize = 4 * 1024 * 1024;
#[cfg(unix)]
const EVICT_MIN_BYTES: usize = 64 * 1024;
const DEFAULT_KEEP_TAIL_TOKENS: usize = 1024;

static KV_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);
#[cfg(unix)]
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Sets the directory for disk-backed KV cache files (`None` clears the explicit override and
/// falls back to `CAUTREO_KV_DIR`).
pub fn set_kv_dir(dir: Option<PathBuf>) {
    if let Ok(mut g) = KV_DIR.lock() {
        *g = dir;
    }
}

/// Active directory for disk-backed KV cache files, if enabled.
pub fn kv_dir() -> Option<PathBuf> {
    if let Ok(g) = KV_DIR.lock() {
        if let Some(p) = g.as_ref() {
            return Some(p.clone());
        }
    }
    std::env::var_os("CAUTREO_KV_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// Number of most-recent tokens kept hot in RAM before cold KV pages are evicted to disk.
pub fn kv_keep_tail_tokens() -> usize {
    std::env::var("CAUTREO_KV_KEEP_TAIL")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_KEEP_TAIL_TOKENS)
}

/// Optional context limit override (`CAUTREO_MAX_CTX`).
pub fn kv_max_ctx_override() -> Option<usize> {
    std::env::var("CAUTREO_MAX_CTX")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
}

#[cfg(unix)]
#[inline]
fn align_up(n: usize, a: usize) -> usize {
    (n + a - 1) & !(a - 1)
}

#[cfg(unix)]
struct DiskKv {
    file: std::fs::File,
    ptr: *mut u16,
    cap_u16: usize,
    len_u16: usize,
    flushed_bytes: usize,
    dir: PathBuf,
}

// SAFETY: DiskKv uniquely owns its file mapping and never shares the raw pointer across aliases.
#[cfg(unix)]
unsafe impl Send for DiskKv {}
#[cfg(unix)]
unsafe impl Sync for DiskKv {}

#[cfg(unix)]
impl DiskKv {
    fn open_in(dir: &Path, cap_bytes: usize) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("kv_store: create dir `{}`: {e}", dir.display()))?;
        let cap_bytes = align_up(cap_bytes.max(PAGE_SIZE), PAGE_SIZE);
        let pid = std::process::id();
        let mut last_err = String::new();
        let (file, path) = loop {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let p = dir.join(format!("kv_{pid}_{id}.bin"));
            match std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&p)
            {
                Ok(f) => break (f, p),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    last_err = e.to_string();
                    continue;
                }
                Err(e) => {
                    return Err(format!("kv_store: open `{}`: {e} ({last_err})", p.display()));
                }
            }
        };
        // Unlink immediately so the OS reclaims the inode on Drop or crash (zero stale files).
        let _ = std::fs::remove_file(&path);
        file.set_len(cap_bytes as u64)
            .map_err(|e| format!("kv_store: ftruncate({cap_bytes}): {e}"))?;
        // SAFETY: fd is valid and sized to cap_bytes; MAP_SHARED backs pages on the temp file.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                cap_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            return Err(format!("kv_store: mmap({cap_bytes}): {err}"));
        }
        Ok(Self {
            file,
            ptr: raw as *mut u16,
            cap_u16: cap_bytes / 2,
            len_u16: 0,
            flushed_bytes: 0,
            dir: dir.to_path_buf(),
        })
    }

    fn grow_to(&mut self, needed_u16: usize) -> Result<(), String> {
        use std::os::unix::io::AsRawFd;
        if needed_u16 <= self.cap_u16 {
            return Ok(());
        }
        let old_bytes = self.cap_u16 * 2;
        let need_bytes = align_up(needed_u16 * 2, PAGE_SIZE);
        let mut new_bytes = old_bytes.max(INIT_BYTES);
        while new_bytes < need_bytes {
            new_bytes = new_bytes
                .checked_mul(2)
                .ok_or_else(|| "kv_store: size overflow".to_string())?;
        }
        self.file
            .set_len(new_bytes as u64)
            .map_err(|e| format!("kv_store: grow ftruncate({new_bytes}): {e}"))?;
        // Map the enlarged range BEFORE unmapping the old one so we never leave `self.ptr` invalid.
        // SAFETY: fd is valid and extended to new_bytes.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                new_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                self.file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            return Err(format!("kv_store: grow mmap({new_bytes}): {err}"));
        }
        // SAFETY: old mapping is live and no longer referenced after pointer swap.
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, old_bytes);
        }
        self.ptr = raw as *mut u16;
        self.cap_u16 = new_bytes / 2;
        Ok(())
    }

    fn as_slice(&self) -> &[u16] {
        // SAFETY: `self.ptr` covers `self.cap_u16 >= self.len_u16` initialized u16 elements.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len_u16) }
    }

    fn as_mut_tail(&mut self, add_u16: usize) -> Result<&mut [u16], String> {
        let new_len = self
            .len_u16
            .checked_add(add_u16)
            .ok_or_else(|| "kv_store: length overflow".to_string())?;
        self.grow_to(new_len)?;
        let start = self.len_u16;
        self.len_u16 = new_len;
        // SAFETY: grown to cover `new_len`, exclusive `&mut self`.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), add_u16) })
    }

    fn evict_cold(&mut self, keep_tail_u16: usize) {
        if self.len_u16 <= keep_tail_u16 {
            return;
        }
        let cold_bytes = ((self.len_u16 - keep_tail_u16) * 2) & !(PAGE_SIZE - 1);
        if cold_bytes < EVICT_MIN_BYTES {
            return;
        }
        // Flush only newly-cold pages once to disk, then unmap PTEs and release clean page cache.
        if cold_bytes > self.flushed_bytes {
            let sync_len = cold_bytes - self.flushed_bytes;
            // SAFETY: `[self.flushed_bytes..cold_bytes]` is page-aligned inside the mapping.
            unsafe {
                let p = (self.ptr as *mut u8).add(self.flushed_bytes) as *mut libc::c_void;
                let rc = libc::msync(p, sync_len, libc::MS_SYNC);
                if rc == 0 {
                    self.flushed_bytes = cold_bytes;
                }
            }
        }
        let drop_bytes = self.flushed_bytes.min(cold_bytes);
        if drop_bytes >= EVICT_MIN_BYTES {
            // SAFETY: `drop_bytes` is page-aligned inside the live MAP_SHARED file mapping.
            unsafe {
                libc::madvise(
                    self.ptr as *mut libc::c_void,
                    drop_bytes,
                    libc::MADV_DONTNEED,
                );
                #[cfg(target_os = "linux")]
                {
                    use std::os::unix::io::AsRawFd;
                    libc::posix_fadvise(
                        self.file.as_raw_fd(),
                        0,
                        drop_bytes as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    );
                }
            }
        }
    }

    fn advise_seq(&self) {
        let used = align_up(self.len_u16 * 2, PAGE_SIZE).min(self.cap_u16 * 2);
        if used >= EVICT_MIN_BYTES {
            // SAFETY: `used` is page-aligned inside the live mapping.
            unsafe {
                libc::madvise(
                    self.ptr as *mut libc::c_void,
                    used,
                    libc::MADV_SEQUENTIAL,
                );
            }
        }
    }
}

#[cfg(unix)]
impl Clone for DiskKv {
    fn clone(&self) -> Self {
        let cap_bytes = align_up((self.len_u16 * 2).max(INIT_BYTES), PAGE_SIZE);
        let mut copy = Self::open_in(&self.dir, cap_bytes).expect("kv_store: clone mmap failed");
        if self.len_u16 > 0 {
            // SAFETY: both mappings are valid and disjoint; copy initialized bytes only.
            unsafe {
                std::ptr::copy_nonoverlapping(self.ptr, copy.ptr, self.len_u16);
            }
            copy.len_u16 = self.len_u16;
        }
        copy
    }
}

#[cfg(unix)]
impl Drop for DiskKv {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.cap_u16 > 0 {
            // SAFETY: matches the exact length of the live mmap.
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.cap_u16 * 2);
            }
        }
    }
}

/// FP16 KV buffer backed either by heap RAM (`Vec<u16>`) or an unlinked sparse SSD `mmap` file.
#[derive(Clone, Default)]
pub struct KvBuf(KvInner);

#[derive(Clone)]
enum KvInner {
    Ram(Vec<u16>),
    #[cfg(unix)]
    Disk(DiskKv),
}

impl Default for KvInner {
    fn default() -> Self {
        Self::Ram(Vec::new())
    }
}

impl Deref for KvBuf {
    type Target = [u16];
    #[inline]
    fn deref(&self) -> &[u16] {
        self.as_slice()
    }
}

impl KvBuf {
    /// Creates a new KV buffer using the configured global `kv_dir` (disk if enabled, else RAM).
    pub fn new() -> Self {
        if let Some(dir) = kv_dir() {
            if let Ok(buf) = Self::new_disk(&dir) {
                return buf;
            }
        }
        Self(KvInner::Ram(Vec::new()))
    }

    /// Creates a RAM-backed KV buffer.
    pub fn new_ram() -> Self {
        Self(KvInner::Ram(Vec::new()))
    }

    /// Creates a disk-backed KV buffer in `dir` (falls back to RAM on non-Unix).
    pub fn new_disk(dir: &Path) -> Result<Self, String> {
        #[cfg(unix)]
        {
            Ok(Self(KvInner::Disk(DiskKv::open_in(dir, INIT_BYTES)?)))
        }
        #[cfg(not(unix))]
        {
            let _ = dir;
            Ok(Self(KvInner::Ram(Vec::new())))
        }
    }

    #[inline]
    pub fn is_disk(&self) -> bool {
        match &self.0 {
            KvInner::Ram(_) => false,
            #[cfg(unix)]
            KvInner::Disk(_) => true,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u16] {
        match &self.0 {
            KvInner::Ram(v) => v.as_slice(),
            #[cfg(unix)]
            KvInner::Disk(d) => d.as_slice(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Appends `src` converted to IEEE f16 bits (identical to `attention::kv_push`).
    pub fn push_f32(&mut self, src: &[f32]) {
        match &mut self.0 {
            KvInner::Ram(v) => {
                let at = v.len();
                v.resize(at + src.len(), 0);
                fk::to_f16(&mut v[at..], src);
            }
            #[cfg(unix)]
            KvInner::Disk(d) => {
                let dst = d
                    .as_mut_tail(src.len())
                    .expect("kv_store: failed to extend disk KV buffer");
                fk::to_f16(dst, src);
            }
        }
    }

    pub fn clear(&mut self) {
        match &mut self.0 {
            KvInner::Ram(v) => v.clear(),
            #[cfg(unix)]
            KvInner::Disk(d) => {
                d.len_u16 = 0;
                d.flushed_bytes = 0;
            }
        }
    }

    pub fn truncate(&mut self, new_len: usize) {
        match &mut self.0 {
            KvInner::Ram(v) => v.truncate(new_len),
            #[cfg(unix)]
            KvInner::Disk(d) => {
                if new_len < d.len_u16 {
                    d.len_u16 = new_len;
                    let used = new_len * 2;
                    if d.flushed_bytes > used {
                        d.flushed_bytes = used & !(PAGE_SIZE - 1);
                    }
                }
            }
        }
    }

    /// Evicts cold prefix pages (everything older than `keep_tail_u16`) to disk on `Disk` buffers.
    pub fn evict_cold(&mut self, _keep_tail_u16: usize) {
        match &mut self.0 {
            KvInner::Ram(_) => {}
            #[cfg(unix)]
            KvInner::Disk(d) => d.evict_cold(_keep_tail_u16),
        }
    }

    /// Hints sequential scan before reading long disk-backed context in attention.
    pub fn advise_seq(&self) {
        match &self.0 {
            KvInner::Ram(_) => {}
            #[cfg(unix)]
            KvInner::Disk(d) => d.advise_seq(),
        }
    }

    /// Estimated RAM bytes held for this KV buffer (for `state_bytes` budget reporting).
    pub fn ram_bytes(&self) -> usize {
        match &self.0 {
            KvInner::Ram(v) => v.len() * 2,
            #[cfg(unix)]
            KvInner::Disk(d) => (d.len_u16 * 2).saturating_sub(d.flushed_bytes),
        }
    }

    /// Logical bytes stored on disk (0 for RAM buffers).
    pub fn disk_bytes(&self) -> usize {
        match &self.0 {
            KvInner::Ram(_) => 0,
            #[cfg(unix)]
            KvInner::Disk(d) => d.len_u16 * 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("cautreo_kv_test_{}_{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn ram_and_disk_bit_identical() {
        let dir = temp_dir("ident");
        let mut ram = KvBuf::new_ram();
        let mut disk = KvBuf::new_disk(&dir).unwrap();
        let dim = 1024usize;
        // 2,500 tokens * 1024 * 2 B = 5.12 MiB (> INIT_BYTES 4 MiB, forces grow_to resize).
        for t in 0..2500usize {
            let v: Vec<f32> = (0..dim)
                .map(|i| ((t * 31 + i * 17) as f32 * 0.001).sin())
                .collect();
            ram.push_f32(&v);
            disk.push_f32(&v);
        }
        assert_eq!(ram.len(), disk.len());
        assert_eq!(ram.as_slice(), disk.as_slice());
        #[cfg(unix)]
        {
            assert!(disk.is_disk());
            assert_eq!(disk.disk_bytes(), 2500 * dim * 2);
        }
        drop(disk);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_evict_cold_preserves_data() {
        let dir = temp_dir("evict");
        let mut ram = KvBuf::new_ram();
        let mut disk = KvBuf::new_disk(&dir).unwrap();
        let dim = 512usize;
        let tokens = 4096usize;
        for t in 0..tokens {
            let v: Vec<f32> = (0..dim)
                .map(|i| (((t * 13 + i * 7) % 1000) as f32 - 500.0) * 0.01)
                .collect();
            ram.push_f32(&v);
            disk.push_f32(&v);
            if t % 64 == 63 {
                disk.evict_cold(256 * dim);
            }
        }
        disk.evict_cold(256 * dim);
        disk.advise_seq();
        assert_eq!(ram.as_slice(), disk.as_slice());
        #[cfg(unix)]
        assert!(disk.ram_bytes() < ram.ram_bytes());
        drop(disk);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_truncate_clear_clone_and_no_leak() {
        let dir = temp_dir("ops");
        let mut a = KvBuf::new_disk(&dir).unwrap();
        let v1: Vec<f32> = (0..128).map(|i| i as f32 * 0.25).collect();
        let v2: Vec<f32> = (0..128).map(|i| -(i as f32) * 0.5).collect();
        a.push_f32(&v1);
        a.push_f32(&v2);
        let b = a.clone();
        a.truncate(128);
        assert_eq!(a.len(), 128);
        assert_eq!(b.len(), 256);
        assert_eq!(&a.as_slice()[..128], &b.as_slice()[..128]);
        a.clear();
        assert!(a.is_empty());
        assert_eq!(b.len(), 256);
        let mut ref_b = KvBuf::new_ram();
        ref_b.push_f32(&v1);
        ref_b.push_f32(&v2);
        assert_eq!(b.as_slice(), ref_b.as_slice());
        drop(a);
        drop(b);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
