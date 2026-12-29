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

#[cfg(target_os = "linux")]
static NO_COLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(target_os = "linux")]
static NO_PAGEOUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Page-cache advice for a slice of a mapped file. Best effort: errors are ignored.
/// On Linux < 5.4 (e.g. Android 11 / kernel 4.14), `MADV_COLD` (20) and `MADV_PAGEOUT` (21)
/// return `EINVAL`; this automatically falls back to `MADV_DONTNEED` after the first probe.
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
            Advice::Cold => {
                if NO_COLD.load(Ordering::Relaxed) {
                    libc::MADV_DONTNEED
                } else {
                    20 // MADV_COLD (Linux 5.4)
                }
            }
            Advice::PageOut => {
                if NO_PAGEOUT.load(Ordering::Relaxed) {
                    libc::MADV_DONTNEED
                } else {
                    21 // MADV_PAGEOUT (Linux 5.4)
                }
            }
            Advice::DontNeed => libc::MADV_DONTNEED,
        };
        // SAFETY: advice only; the range lies in a live read-only mapping (rounded to pages of
        // the same mapping: tensors sit inside one file mapping).
        let rc = unsafe { libc::madvise(s as *mut libc::c_void, e - s, adv) };
        if rc != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL) {
            match (a, adv) {
                (Advice::Cold, 20) => {
                    NO_COLD.store(true, Ordering::Relaxed);
                    // SAFETY: fallback to MADV_DONTNEED on the same read-only page-aligned range.
                    unsafe {
                        libc::madvise(s as *mut libc::c_void, e - s, libc::MADV_DONTNEED);
                    }
                }
                (Advice::PageOut, 21) => {
                    NO_PAGEOUT.store(true, Ordering::Relaxed);
                    // SAFETY: fallback to MADV_DONTNEED on the same read-only page-aligned range.
                    unsafe {
                        libc::madvise(s as *mut libc::c_void, e - s, libc::MADV_DONTNEED);
                    }
                }
                _ => {}
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (b, a);
    }
}

#[cfg(target_os = "linux")]
mod prefetch {
    use super::{advise, Advice};
    use std::marker::PhantomData;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    const WORKERS: usize = 4;

    #[cfg(target_arch = "aarch64")]
    fn small_cores() -> &'static [usize] {
        static CORES: OnceLock<Vec<usize>> = OnceLock::new();
        CORES.get_or_init(|| {
            let mut list = Vec::new();
            for cpu in 0..32usize {
                let p = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
                if let Ok(s) = std::fs::read_to_string(&p) {
                    if let Ok(freq) = s.trim().parse::<u64>() {
                        list.push((freq, cpu));
                    }
                }
            }
            if list.len() < 2 {
                return Vec::new();
            }
            let f_min = list.iter().map(|&(f, _)| f).min().unwrap_or(0);
            let f_max = list.iter().map(|&(f, _)| f).max().unwrap_or(0);
            if f_min == f_max {
                return Vec::new();
            }
            // Ascending by max frequency so slots 0..3 bind to Silver cores (e.g. cpu0..3 on SD855).
            list.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            list.into_iter().map(|(_, cpu)| cpu).collect()
        })
    }

    #[cfg(target_arch = "aarch64")]
    fn pin_small_core(slot: usize) {
        extern "C" {
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const usize) -> i32;
        }
        let cores = small_cores();
        let Some(&cpu) = cores.get(slot) else {
            return;
        };
        let bits = usize::BITS as usize;
        let word = cpu / bits;
        let mut mask = [0usize; 16];
        if word >= mask.len() {
            return;
        }
        mask[word] = 1usize << (cpu % bits);
        // SAFETY: stack buffer of exact cpusetsize passed to sched_setaffinity.
        unsafe {
            let _ = sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr());
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    #[inline]
    fn pin_small_core(_slot: usize) {}

    struct Job {
        epoch: u64,
        ranges: Vec<(usize, usize)>,
    }

    struct Shared {
        state: Mutex<Job>,
        wake: Condvar,
        epoch: AtomicU64,
        next: AtomicUsize,
        remaining: AtomicUsize,
        done_lock: Mutex<()>,
        done: Condvar,
        in_flight: AtomicBool,
    }

    struct Pool {
        sh: Arc<Shared>,
    }

    fn worker(sh: Arc<Shared>, slot: usize) {
        pin_small_core(slot);
        let mut seen = 0u64;
        loop {
            let mut g = sh.state.lock().unwrap_or_else(|e| e.into_inner());
            while g.epoch == seen {
                g = sh.wake.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            seen = g.epoch;
            let len = g.ranges.len();
            let ptr = g.ranges.as_ptr();
            drop(g);

            loop {
                let i = sh.next.fetch_add(1, Ordering::Relaxed);
                if i >= len {
                    break;
                }
                // SAFETY: `ranges` is not mutated until `remaining` reaches 0 and caller drops
                // the `PrefetchGuard` (or finishes waiting), so `ptr.add(i)` is valid and immutable.
                let (addr, sz) = unsafe { *ptr.add(i) };
                // SAFETY: `PrefetchGuard<'a>` keeps the caller's slices alive until all workers finish.
                let sl = unsafe { std::slice::from_raw_parts(addr as *const u8, sz) };
                advise(sl, Advice::WillNeed);
            }
            if sh.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _d = sh.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                sh.in_flight.store(false, Ordering::Release);
                sh.done.notify_all();
            }
        }
    }

    fn pool() -> Option<&'static Pool> {
        if std::env::var("CAUTREO_PREFETCH").as_deref() == Ok("0") {
            return None;
        }
        static POOL: OnceLock<Pool> = OnceLock::new();
        Some(POOL.get_or_init(|| {
            let sh = Arc::new(Shared {
                state: Mutex::new(Job {
                    epoch: 0,
                    ranges: Vec::new(),
                }),
                wake: Condvar::new(),
                epoch: AtomicU64::new(0),
                next: AtomicUsize::new(0),
                remaining: AtomicUsize::new(0),
                done_lock: Mutex::new(()),
                done: Condvar::new(),
                in_flight: AtomicBool::new(false),
            });
            for slot in 0..WORKERS {
                let s = Arc::clone(&sh);
                let _ = std::thread::Builder::new()
                    .name(format!("cautreo-io{slot}"))
                    .spawn(move || worker(s, slot));
            }
            Pool { sh }
        }))
    }

    fn wait_done(sh: &Shared) {
        if !sh.in_flight.load(Ordering::Acquire) {
            return;
        }
        let mut g = sh.done_lock.lock().unwrap_or_else(|e| e.into_inner());
        while sh.in_flight.load(Ordering::Acquire) {
            g = sh.done.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Guard that ensures all in-flight prefetch workers finish before the borrowed slices expire.
    pub struct PrefetchGuard<'a> {
        sh: Option<&'static Shared>,
        _ph: PhantomData<&'a [u8]>,
    }

    impl Drop for PrefetchGuard<'_> {
        fn drop(&mut self) {
            if let Some(sh) = self.sh.take() {
                wait_done(sh);
            }
        }
    }

    pub fn begin<'a>(slices: &[&'a [u8]]) -> PrefetchGuard<'a> {
        if slices.is_empty() {
            return PrefetchGuard { sh: None, _ph: PhantomData };
        }
        let Some(p) = pool() else {
            return PrefetchGuard { sh: None, _ph: PhantomData };
        };
        if slices.len() == 1 {
            advise(slices[0], Advice::WillNeed);
            return PrefetchGuard { sh: None, _ph: PhantomData };
        }
        let sh = &*p.sh;
        // Serialize overlapping callers safely without ever losing a wakeup.
        wait_done(sh);
        {
            let mut g = sh.state.lock().unwrap_or_else(|e| e.into_inner());
            g.ranges.clear();
            g.ranges.reserve(slices.len());
            for s in slices {
                if !s.is_empty() {
                    g.ranges.push((s.as_ptr() as usize, s.len()));
                }
            }
            if g.ranges.is_empty() {
                return PrefetchGuard { sh: None, _ph: PhantomData };
            }
            sh.next.store(0, Ordering::Relaxed);
            sh.remaining.store(WORKERS, Ordering::Release);
            sh.in_flight.store(true, Ordering::Release);
            g.epoch += 1;
            sh.epoch.store(g.epoch, Ordering::Release);
        }
        sh.wake.notify_all();
        PrefetchGuard { sh: Some(sh), _ph: PhantomData }
    }
}

#[cfg(not(target_os = "linux"))]
mod prefetch {
    use std::marker::PhantomData;
    pub struct PrefetchGuard<'a>(PhantomData<&'a [u8]>);
    pub fn begin<'a>(_slices: &[&'a [u8]]) -> PrefetchGuard<'a> {
        PrefetchGuard(PhantomData)
    }
}

pub use prefetch::PrefetchGuard;

/// Starts parallel `MADV_WILLNEED` prefetching on the small-core IO pool (Linux aarch64).
/// The returned guard blocks on drop until all workers finish accessing `slices`.
pub fn prefetch_begin<'a>(slices: &[&'a [u8]]) -> PrefetchGuard<'a> {
    prefetch::begin(slices)
}

/// Prefetches `slices` in parallel and waits until all `madvise` calls complete.
pub fn prefetch_slices(slices: &[&[u8]]) {
    drop(prefetch::begin(slices));
}

#[cfg(test)]
mod tests {
    use super::{parse_size, prefetch_begin, prefetch_slices};
    #[test]
    fn sizes() {
        assert_eq!(parse_size("6G"), Some(6 << 30));
        assert_eq!(parse_size("6gib"), Some(6 << 30));
        assert_eq!(parse_size("512MB"), Some(512 << 20));
        assert_eq!(parse_size("1.5g"), Some(3 << 29));
        assert_eq!(parse_size("1000"), Some(1000));
        assert_eq!(parse_size("x"), None);
    }

    #[test]
    fn prefetch_empty_single_and_batch() {
        let empty: [&[u8]; 0] = [];
        prefetch_slices(&empty);
        let buf = vec![0u8; 8192];
        let one: [&[u8]; 1] = [&buf[..4096]];
        prefetch_slices(&one);
        let many: Vec<&[u8]> = (0..16).map(|i| &buf[(i % 2) * 4096..((i % 2) + 1) * 4096]).collect();
        let g = prefetch_begin(&many);
        drop(g);
    }
}
