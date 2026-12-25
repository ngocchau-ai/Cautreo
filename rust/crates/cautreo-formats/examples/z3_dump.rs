//! Dumps `n` z3 rows starting at index `r0` as f32 into a binary file (for the RMS comparison
//! against the GGUF IQ4_NL table). Usage: z3_dump <table.z3> <r0> <n> <out.f32>
use cautreo_formats::z3::{Z3Table, Z3_ROW_WIDTH};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: z3_dump <table.z3> <r0> <n> <out.f32>");
        std::process::exit(2);
    }
    let t = Z3Table::open(&a[1]).expect("open");
    let r0: u64 = a[2].parse().expect("r0");
    let n: usize = a[3].parse().expect("n");
    let mut out = vec![0f32; n * Z3_ROW_WIDTH];
    t.decode_rows(r0, n, &mut out).expect("decode");
    let mut bytes = Vec::with_capacity(out.len() * 4);
    for v in &out {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&a[4], bytes).expect("write");
}
