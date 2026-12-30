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

/// Bytes of the 4 KB pages that `[p, p + n)` touches.
pub fn page_span(p: usize, n: usize) -> u64 {
    const PAGE: usize = 4096;
    if n == 0 { 0 } else { ((p + n).next_multiple_of(PAGE) - p / PAGE * PAGE) as u64 }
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
    #[cfg(windows)]
    win::advise(b, a);
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = (b, a);
    }
}

/// Whether `advise` can hand pages back on this system. Where it cannot, a RAM limit only sizes
/// the resident set on paper, so the loader says so instead of ignoring the setting silently.
pub const fn can_release() -> bool {
    cfg!(any(target_os = "linux", windows))
}

/// Windows: caps the working set of this process at `limit` bytes (`None` lifts a cap set
/// earlier). The memory manager then trims the coldest pages itself, so mapped weights cannot
/// grow past the limit even when the expert budget guessed too high; trimmed file pages go to
/// the standby list, which counts as available RAM. `CAUTREO_RAM_HARD=0` turns the cap off.
/// Elsewhere this does nothing (Linux: use a cgroup).
pub fn cap_working_set(limit: Option<u64>) -> Result<(), String> {
    #[cfg(windows)]
    return win::cap_working_set(limit);
    #[cfg(not(windows))]
    {
        let _ = limit;
        Ok(())
    }
}

#[cfg(windows)]
mod win {
    use super::Advice;
    use core::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};

    const PAGE: usize = 4096;

    /// WIN32_MEMORY_RANGE_ENTRY
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Range {
        addr: *const c_void,
        len: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn VirtualUnlock(addr: *const c_void, len: usize) -> i32;
        fn PrefetchVirtualMemory(process: *mut c_void, n: usize, ranges: *const Range, flags: u32) -> i32;
        fn SetProcessWorkingSetSizeEx(process: *mut c_void, min: usize, max: usize, flags: u32) -> i32;
    }

    /// Prefetch and release are hints: a failure is reported once, then ignored.
    fn warn_once(flag: &AtomicBool, what: &str) {
        if !flag.swap(true, Ordering::Relaxed) {
            eprintln!("warning: {what} failed: {}", std::io::Error::last_os_error());
        }
    }

    /// Reads all ranges ahead with one call, so the memory manager can merge the disk reads.
    pub fn prefetch(slices: &[&[u8]]) {
        static WARNED: AtomicBool = AtomicBool::new(false);
        let r: Vec<Range> = slices.iter().filter(|s| !s.is_empty()).map(|s| Range { addr: s.as_ptr().cast(), len: s.len() }).collect();
        if r.is_empty() {
            return;
        }
        // SAFETY: `r` holds valid ranges of live slices; the call only reads pages in.
        if unsafe { PrefetchVirtualMemory(GetCurrentProcess(), r.len(), r.as_ptr(), 0) } == 0 {
            warn_once(&WARNED, "PrefetchVirtualMemory");
        }
    }

    pub fn advise(b: &[u8], a: Advice) {
        match a {
            Advice::WillNeed => prefetch(&[b]),
            // Windows sets the read-ahead mode when a file is opened, not per range.
            Advice::Random => {}
            // Unlocking pages that are not locked takes them out of the working set: file pages
            // go to the standby list, first in line when RAM is needed, contents kept until then.
            // Only pages fully inside the range, so neighbours stay.
            Advice::PageOut | Advice::DontNeed | Advice::Cold => {
                let start = b.as_ptr() as usize;
                let (s, e) = ((start + PAGE - 1) & !(PAGE - 1), (start + b.len()) & !(PAGE - 1));
                if e > s {
                    // SAFETY: the range lies inside the live slice `b`; page contents are kept.
                    // The return value is 0 with ERROR_NOT_LOCKED here by design.
                    unsafe { VirtualUnlock(s as *const c_void, e - s) };
                }
            }
        }
    }

    pub fn cap_working_set(limit: Option<u64>) -> Result<(), String> {
        static CAPPED: AtomicBool = AtomicBool::new(false);
        const MIN_DISABLE: u32 = 2;
        const MAX_ENABLE: u32 = 4;
        const MAX_DISABLE: u32 = 8;
        let (max, flag) = match limit {
            Some(_) if std::env::var("CAUTREO_RAM_HARD").as_deref() == Ok("0") => return Ok(()),
            Some(v) => (usize::try_from(v).unwrap_or(usize::MAX).max(64 << 20) & !(PAGE - 1), MAX_ENABLE),
            None if !CAPPED.load(Ordering::Relaxed) => return Ok(()),
            None => (64 << 20, MAX_DISABLE),
        };
        // SAFETY: plain call on the current process.
        if unsafe { SetProcessWorkingSetSizeEx(GetCurrentProcess(), 1 << 20, max, MIN_DISABLE | flag) } == 0 {
            return Err(format!("SetProcessWorkingSetSizeEx: {}", std::io::Error::last_os_error()));
        }
        CAPPED.store(limit.is_some(), Ordering::Relaxed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{page_span, parse_size};
    #[test]
    fn spans_whole_pages() {
        for (p, n, want) in [(0, 0, 0), (5, 0, 0), (0, 1, 1), (4095, 1, 1), (4095, 2, 2), (4096, 4096, 1), (1, 8192, 3)] {
            assert_eq!(page_span(p, n), want * 4096, "{p} {n}");
        }
    }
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
