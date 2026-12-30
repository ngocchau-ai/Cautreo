//! Fingerprint of a whole ZTAB table, the number `z3run <table> --check` prints.
//!   van_tay <table.z3> [<offset> <size>]
use doc_nen::table::Table;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(unix)]
fn map(f: &std::fs::File, len: usize) -> &'static [u8] {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn mmap(a: *mut u8, n: usize, p: i32, f: i32, fd: i32, o: i64) -> *const u8;
    }
    // SAFETY: a read-only mapping of the whole file, never unmapped; the file is not changed.
    unsafe {
        let p = mmap(std::ptr::null_mut(), len, 1, 1, f.as_raw_fd(), 0);
        assert!(p as isize != -1, "mmap");
        std::slice::from_raw_parts(p, len)
    }
}
/// Reads the file into memory.
#[cfg(not(unix))]
fn map(mut f: &std::fs::File, len: usize) -> &'static [u8] {
    let mut b = Vec::with_capacity(len);
    std::io::Read::read_to_end(&mut f, &mut b).expect("read");
    b.leak()
}

fn main() {
    let path = std::env::args().nth(1).expect("table file");
    let f = std::fs::File::open(&path).expect("open");
    let len = f.metadata().expect("size").len() as usize;
    let b = map(&f, len);
    // a table inside a GGUF file: its offset and size
    let part: Vec<usize> = std::env::args()
        .skip(2)
        .map(|a| a.parse().expect("number"))
        .collect();
    let b = if let [at, n] = part[..] {
        &b[at..at + n]
    } else {
        b
    };
    let t = Table::open(b).expect("table");
    let head = t.gguf_header(b).expect("ZTAB table");
    let row = t.width() * 2;
    let total = head.len() as u64 + t.rows() * row as u64;
    const C: u64 = 1 << 20;
    let (next, sum) = (AtomicU64::new(0), AtomicU64::new(0));
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
            s.spawn(|| {
                let (mut buf, mut y) = (vec![0u8; C as usize], [0f32; 128]);
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i * C >= total {
                        break;
                    }
                    buf.fill(0);
                    let end = total.min((i + 1) * C);
                    let mut at = i * C;
                    while at < end {
                        let o = (at - i * C) as usize;
                        let n = if at < head.len() as u64 {
                            let n = (head.len() as u64 - at).min(end - at) as usize;
                            buf[o..o + n].copy_from_slice(&head[at as usize..][..n]);
                            n
                        } else {
                            let p = at - head.len() as u64;
                            let skip = (p % row as u64) as usize;
                            let n = ((row - skip) as u64).min(end - at) as usize;
                            t.row(b, p / row as u64, &mut y).expect("row");
                            for (k, v) in buf[o..o + n].iter_mut().enumerate() {
                                *v = y[(skip + k) / 2].to_bits().to_le_bytes()[2 + (skip + k) % 2];
                            }
                            n
                        };
                        at += n as u64;
                    }
                    let mut h = 1469598103934665603u64 ^ i;
                    for w in buf.as_chunks::<8>().0 {
                        h = (h ^ u64::from_le_bytes(*w)).wrapping_mul(1099511628211);
                        h ^= h >> 29;
                    }
                    sum.fetch_add(h, Relaxed);
                }
            });
        }
    });
    println!(
        "{} {t:?} fingerprint {:016x}",
        path.rsplit('/').next().unwrap_or(""),
        sum.into_inner()
    );
}
