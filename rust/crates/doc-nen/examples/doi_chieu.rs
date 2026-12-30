//! Rust side of the cross-check: same inputs as `kiem/doi_chieu.cpp`, compared with its output
//! bit for bit, on every path this CPU has.
//!   doi_chieu ben   <file> <offset> <size> <n> <rows> <cols> <seed> <reference>
//!   doi_chieu table <file> <offset> <size> <stride> <reference>
use doc_nen::ben::{Cpu, DownLut, Experts, Lut};
use std::io::{Read, Seek, SeekFrom};

fn main() {
    let v: Vec<String> = std::env::args().collect();
    let num = |i: usize| v[i].parse::<u64>().expect("number");
    let mut b = vec![0u8; num(4) as usize];
    let mut f = std::fs::File::open(&v[2]).expect("file");
    f.seek(SeekFrom::Start(num(3))).expect("seek");
    f.read_exact(&mut b).expect("read");
    let want = std::fs::read(v.last().expect("reference")).expect("reference");
    let mut want = want
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c));
    let (mut n, mut diff) = (0u64, 0u64);
    let mut cmp = |y: &[f32]| {
        for v in y {
            n += 1;
            diff += (want.next() != Some(v.to_bits())) as u64;
        }
    };
    if v[1] == "table" {
        let t = doc_nen::table::Table::open(&b).expect("table");
        let mut y = [0f32; 128];
        for r in (0..t.rows()).step_by(num(5) as usize) {
            t.row(&b, r, &mut y).expect("row");
            cmp(&y[..t.width()]);
        }
        println!("{t:?}: {n} values, {diff} differ");
    } else {
        let (ne, rows, cols) = (num(5) as usize, num(6) as usize, num(7) as usize);
        let ix = Experts::parse(&b, ne, rows, cols).expect("index");
        let mut s = num(8);
        let (mut lut, mut dl) = (Lut::default(), DownLut::default());
        for e in 0..ne {
            let x: Vec<f32> = (0..cols)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (s >> 40) as f32 / (1u32 << 23) as f32 - 1.0
                })
                .collect();
            let mut out = Vec::new();
            for cpu in [Cpu::detect(), Cpu::scalar()] {
                let mut y = vec![0f32; rows];
                if ix.is_down() {
                    ix.down_tables(cpu, e, &x, &mut dl);
                    ix.mul_down(cpu, &b, 0, &dl, &mut y);
                } else {
                    lut.build(cpu, &x, ix.codebooks(e));
                    for (g, y) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                        ix.mul_wide(cpu, &b, e, g, &lut, y);
                    }
                }
                out.push(y);
            }
            assert!(
                out[0]
                    .iter()
                    .zip(&out[1])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "expert {e}: {} and scalar differ",
                Cpu::detect().name()
            );
            cmp(&out[0]);
        }
        println!("BEN {ne} x {rows} x {cols}: {n} values, {diff} differ from C++");
    }
    std::process::exit((diff != 0 || want.next().is_some()) as i32);
}
