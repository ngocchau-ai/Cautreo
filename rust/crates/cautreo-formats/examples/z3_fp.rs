//! Full-table fingerprint of a `.z3` file: the same hash the reference `ZTable::check` prints
//! (`z3run --check` -> `fingerprint 04641588df158ebb` for Qwen4-35B-A3B-engram.z3), computed
//! with this Rust decoder over all rows. Usage: z3_fp <table.z3> [threads]
use cautreo_formats::z3::{Z3Table, Z3_ROW_WIDTH};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

const C: u64 = 1 << 20;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: z3_fp <table.z3> [threads]");
        std::process::exit(2);
    }
    let threads: usize = a
        .get(2)
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4));
    let t = Arc::new(Z3Table::open(&a[1]).expect("open"));
    let g = t.ghead() as u64;
    let vsize = g + t.rows() * 256;
    let n = vsize.div_ceil(C);
    let nx = AtomicU64::new(0);
    let sum = AtomicU64::new(0);
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            let (t, nx, sum) = (t.clone(), &nx, &sum);
            s.spawn(move || {
                let mut buf = vec![0u8; C as usize];
                let mut gh = vec![0u8; g as usize];
                let ng = t.read_ghead(&mut gh) as u64;
                let max_rows = (C as usize).div_ceil(256) + 1;
                let mut y = vec![0f32; max_rows * Z3_ROW_WIDTH];
                let mut bf = vec![0u8; max_rows * 256];
                loop {
                    let i = nx.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    buf.iter_mut().for_each(|b| *b = 0);
                    let off = i * C;
                    let len = C.min(vsize - off);
                    let end = off + len;
                    // header bytes first (ghead bytes of the GGUF header the table stands for)
                    let mut o = 0usize;
                    if off < g {
                        let he = (g.min(end) - off) as usize;
                        let s0 = off as usize;
                        let cnt = he.min(ng.saturating_sub(off) as usize);
                        buf[..cnt].copy_from_slice(&gh[s0..s0 + cnt]);
                        o += cnt;
                    }
                    // whole rows (a 256-byte row can straddle two chunks)
                    let p = off + o as u64;
                    if p < end {
                        let r0 = (p - g) / 256;
                        let ro = ((p - g) % 256) as usize;
                        let take = (end - p) as usize;
                        let nrows = (ro + take).div_ceil(256);
                        t.decode_rows(r0, nrows, &mut y).expect("decode rows");
                        for j in 0..nrows * Z3_ROW_WIDTH {
                            let mut u = y[j].to_bits();
                            u += 0x7fff + ((u >> 16) & 1);
                            bf[j * 2..j * 2 + 2].copy_from_slice(&((u >> 16) as u16).to_le_bytes());
                        }
                        buf[o..o + take].copy_from_slice(&bf[ro..ro + take]);
                    }
                    let mut h: u64 = 1469598103934665603 ^ i;
                    for w in buf.chunks_exact(8) {
                        let x = u64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]);
                        h = (h ^ x).wrapping_mul(1099511628211);
                        h ^= h >> 29;
                    }
                    sum.fetch_add(h, Ordering::Relaxed);
                }
            });
        }
    });
    println!(
        "fingerprint {:016x}, {} rows, {:.1}s",
        sum.load(Ordering::Relaxed),
        t.rows(),
        t0.elapsed().as_secs_f64()
    );
}
