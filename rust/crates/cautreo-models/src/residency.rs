//! RAM limit for memory-mapped weights (round 13). The limit is a user setting (`--ram-limit`
//! on the command line, a field in the Desktop App, or `CAUTREO_RAM_LIMIT`). MoE models turn
//! it into a budget of resident experts and give the kernel page-cache advice: prefetch an
//! expert on a miss, push an evicted expert out, read the PLE table without readahead.
//! Hard enforcement (a cgroup) stays the operating system's job; this keeps the hot set inside
//! the limit so the OS does not have to evict weights the next token needs.
use std::sync::atomic::{AtomicU64, Ordering};

static LIMIT: AtomicU64 = AtomicU64::new(0);

/// Sets the limit in bytes. 0 = not set (`CAUTREO_RAM_LIMIT` applies), `u64::MAX` = no limit
/// (also overrides the environment).
pub fn set_ram_limit(bytes: u64) {
    LIMIT.store(bytes, Ordering::Relaxed);
}

/// The limit in bytes, if any.
pub fn ram_limit() -> Option<u64> {
    match LIMIT.load(Ordering::Relaxed) {
        0 => std::env::var("CAUTREO_RAM_LIMIT").ok().and_then(|s| parse_size(&s)).filter(|v| *v > 0 && *v != u64::MAX),
        u64::MAX => None,
        v => Some(v),
    }
}

/// "6G", "6GB", "6GiB", "512M", "1.5g", "6442450944" (binary units).
pub fn parse_size(s: &str) -> Option<u64> {
    if matches!(s.trim().to_ascii_lowercase().as_str(), "" | "none" | "off" | "0") {
        return Some(u64::MAX);
    }
    let t = s.trim().to_ascii_lowercase();
    let t = t.trim_end_matches('b').trim_end_matches('i');
    let (num, mult) = match t.chars().last()? {
        'k' => (&t[..t.len() - 1], 1u64 << 10),
        'm' => (&t[..t.len() - 1], 1 << 20),
        'g' => (&t[..t.len() - 1], 1 << 30),
        't' => (&t[..t.len() - 1], 1 << 40),
        _ => (t, 1),
    };
    let v: f64 = num.trim().parse().ok()?;
    (v.is_finite() && v >= 0.0).then(|| (v * mult as f64) as u64)
}

#[derive(Clone, Copy, Debug)]
pub enum Advice {
    /// read ahead now (whole pages around the range)
    WillNeed,
    /// reclaim now (only pages fully inside the range)
    PageOut,
    /// unmap from this process now, leaving the pages in the shared page cache (only pages
    /// fully inside the range; the kernel reclaims them later like any cached file data)
    DontNeed,
    /// evict first under pressure (pages around the range)
    Cold,
    /// no readahead on faults (pages around the range)
    Random,
}

/// What an expert eviction does (env `CAUTREO_EVICT`): `pageout` (default) drops the pages from
/// RAM at once; `dontneed` only unmaps them (cheap, the page cache keeps them until the OS needs
/// the memory); `cold` marks them first to go under pressure.
pub fn evict_advice() -> Advice {
    static A: std::sync::OnceLock<Advice> = std::sync::OnceLock::new();
    *A.get_or_init(|| match std::env::var("CAUTREO_EVICT").as_deref() {
        Ok("dontneed") => Advice::DontNeed,
        Ok("cold") => Advice::Cold,
        _ => Advice::PageOut,
    })
}

/// Asks for transparent huge pages on an allocation (Linux only, best effort).
pub fn huge_pages(p: *mut u8, len: usize) {
    #[cfg(target_os = "linux")]
    // SAFETY: advice on a live allocation of `len` bytes that starts on a 2 MB boundary.
    unsafe {
        libc::madvise(p as *mut libc::c_void, len, libc::MADV_HUGEPAGE);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (p, len);
}

/// RAM the system can still hand out, in bytes (`None` when it cannot be read).
pub fn available_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let t = std::fs::read_to_string("/proc/meminfo").ok()?;
        let l = t.lines().find(|l| l.starts_with("MemAvailable:"))?;
        l.split_whitespace().nth(1)?.parse::<u64>().ok().map(|k| k * 1024)
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Ms {
            len: u32,
            load: u32,
            v: [u64; 7],
        }
        extern "system" {
            fn GlobalMemoryStatusEx(m: *mut Ms) -> i32;
        }
        let mut m = Ms { len: std::mem::size_of::<Ms>() as u32, load: 0, v: [0; 7] };
        // SAFETY: `m` is a MEMORYSTATUSEX with its length field set.
        (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.v[1])
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    None
}

/// Page-cache advice for a slice of a mapped file. Best effort: errors are ignored.
pub fn advise(b: &[u8], a: Advice) {
    #[cfg(target_os = "linux")]
    {
        if b.is_empty() {
            return;
        }
        const PAGE: usize = 4096;
        let start = b.as_ptr() as usize;
        let end = start + b.len();
        let (s, e) = match a {
            Advice::PageOut | Advice::DontNeed => ((start + PAGE - 1) & !(PAGE - 1), end & !(PAGE - 1)),
            _ => (start & !(PAGE - 1), (end + PAGE - 1) & !(PAGE - 1)),
        };
        if e <= s {
            return;
        }
        let adv = match a {
            Advice::WillNeed => libc::MADV_WILLNEED,
            Advice::Random => libc::MADV_RANDOM,
            Advice::Cold => 20,    // MADV_COLD (Linux 5.4)
            Advice::PageOut => 21, // MADV_PAGEOUT (Linux 5.4)
            Advice::DontNeed => libc::MADV_DONTNEED,
        };
        // SAFETY: advice only; the range lies in a live read-only mapping (rounded to pages of
        // the same mapping: tensors sit inside one file mapping).
        unsafe {
            libc::madvise(s as *mut libc::c_void, e - s, adv);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (b, a);
    }
}

#[cfg(test)]
mod tests {
    use super::parse_size;
    #[test]
    fn sizes() {
        assert_eq!(parse_size("6G"), Some(6 << 30));
        assert_eq!(parse_size("6gib"), Some(6 << 30));
        assert_eq!(parse_size("512MB"), Some(512 << 20));
        assert_eq!(parse_size("1.5g"), Some(3 << 29));
        assert_eq!(parse_size("1000"), Some(1000));
        assert_eq!(parse_size("x"), None);
    }
}
