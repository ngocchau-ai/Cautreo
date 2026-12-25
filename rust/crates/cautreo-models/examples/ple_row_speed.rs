//! Per-row cost of the two PLE table readers: z3 decode (`Z3Table::decode_row`) vs GGUF
//! IQ4_NL dequant (`cautreo_kernels::dequant_row`), single thread, 16 rows per token (the
//! model's PLE head count). Usage: ple_row_speed <table.z3> <gguf_iq4nl_rows_file> [iters]
use cautreo_formats::z3::{Z3Table, Z3_ROW_WIDTH};
use cautreo_tensor::DType;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: ple_row_speed <table.z3> <iq4nl_bytes.bin> [iters]");
        std::process::exit(2);
    }
    let t = Z3Table::open(&a[1]).expect("open z3");
    let iq = std::fs::read(&a[2]).expect("iq4nl file");
    let iters: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(20_000);
    let mut out = [0f32; Z3_ROW_WIDTH];

    // z3: pseudo-random rows like the PLE hash gather
    let t0 = std::time::Instant::now();
    let mut st = 12345u64;
    for i in 0..iters {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let r = (st >> 33) % t.rows();
        std::hint::black_box(t.decode_row(r, &mut out).unwrap());
        std::hint::black_box(out[0]);
        let _ = i;
    }
    let z3_s = t0.elapsed().as_secs_f64();

    // z3 CPU only: contiguous rows (sequential reads) to separate pread/page-cache cost
    let t2 = std::time::Instant::now();
    let stride = 4096usize;
    for i in 0..iters {
        let r = (i % stride) as u64 + (i as u64 / stride as u64) * 1000;
        std::hint::black_box(t.decode_row(r % t.rows(), &mut out).unwrap());
    }
    let z3_seq_s = t2.elapsed().as_secs_f64();

    let rows = iq.len() / 72;
    let t1 = std::time::Instant::now();
    let mut st = 12345u64;
    for _ in 0..iters {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let r = (st >> 33) % rows as u64;
        cautreo_kernels::dequant_row(DType::IQ4NL, &iq[r as usize * 72..r as usize * 72 + 72], &mut out);
        std::hint::black_box(out[0]);
    }
    let iq_s = t1.elapsed().as_secs_f64();

    let us = |s: f64| s / iters as f64 * 1e6;
    println!(
        "{{\"iters\":{iters},\"rows_per_token\":16,\"z3_us_per_row\":{:.2},\"z3_us_per_row_seq\":{:.2},\"z3_us_per_token\":{:.1},\"iq4nl_us_per_row\":{:.2},\"iq4nl_us_per_token\":{:.1},\"z3_rows_per_s\":{:.0},\"iq4nl_rows_per_s\":{:.0}}}",
        us(z3_s),
        us(z3_seq_s),
        us(z3_s) * 16.0,
        us(iq_s),
        us(iq_s) * 16.0,
        iters as f64 / z3_s,
        iters as f64 / iq_s
    );
}
