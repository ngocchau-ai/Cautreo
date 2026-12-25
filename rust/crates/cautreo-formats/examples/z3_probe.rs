//! Probe: prints a per-row FNV-1a hash of the decoded f32 row and of its BF16 rounding, the
//! same hashes the reference C++ probe prints, so the two decoders can be compared bit-exactly.
//! Usage: z3_probe <table.z3> <rowlist-file>
use cautreo_formats::z3::{Z3Table, Z3_ROW_WIDTH};
use std::io::Write;

fn fnv(p: &[u8], mut h: u64) -> u64 {
    for b in p {
        h ^= *b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: z3_probe <table.z3> <rowlist-file>");
        std::process::exit(2);
    }
    let t = Z3Table::open(&a[1]).expect("open");
    let txt = std::fs::read_to_string(&a[2]).expect("rowlist");
    let out = std::io::stdout();
    let mut o = out.lock();
    let mut y = [0f32; Z3_ROW_WIDTH];
    let mut bf = [0u16; Z3_ROW_WIDTH];
    for w in txt.split_whitespace() {
        let r: u64 = w.parse().expect("row");
        t.decode_row(r, &mut y).expect("decode");
        let mut bits = [0u8; 512];
        for (j, v) in y.iter().enumerate() {
            bits[j * 4..j * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut bb = [0u8; 256];
        for (j, v) in bf.iter_mut().enumerate() {
            let mut u = y[j].to_bits();
            u += 0x7fff + ((u >> 16) & 1);
            *v = (u >> 16) as u16;
            bb[j * 2..j * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
        writeln!(o, "{r} f32={:016x} bf16={:016x}", fnv(&bits, 1469598103934665603), fnv(&bb, 1469598103934665603)).unwrap();
    }
}
