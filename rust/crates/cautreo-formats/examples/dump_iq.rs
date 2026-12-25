//! Dumps one tensor's first N blocks dequantised to f32, for cross-checking against ggml.
//! `cargo run --release -p cautreo-formats --example dump_iq -- <model.gguf> <tensor> <n_blocks> <out.f32>`
use cautreo_formats::gguf::{GgufFile, GgmlType};
use cautreo_tensor::DType;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let f = GgufFile::open(&a[1]).expect("open gguf");
    let t = f.find(&a[2]).expect("tensor");
    let n_blocks: usize = a[3].parse().unwrap();
    let dt: DType = t.ggml_type.dtype().expect("dtype");
    let raw = f.tensor_raw(&a[2]).expect("raw");
    let be = dt.block_elems();
    let bb = dt.block_bytes();
    let take = (n_blocks * bb).min(raw.len());
    let mut out = vec![0f32; take / bb * be];
    cautreo_tensor::iq::dequant_row(dt, &raw[..take], &mut out);
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&a[4], &bytes).unwrap();
    // also dump the raw blocks so ggml gets identical input
    std::fs::write(format!("{}.raw", a[4]), &raw[..take]).unwrap();
    eprintln!(
        "{} {:?} block ({be},{bb}) {} blocks -> {}",
        a[2],
        t.ggml_type,
        take / bb,
        a[4]
    );
    let _ = GgmlType::Q8_0;
}
